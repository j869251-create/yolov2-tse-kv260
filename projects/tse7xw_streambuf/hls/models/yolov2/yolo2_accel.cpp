#include "yolo2_accel.hpp"
#include "yolo2_accel_internal.hpp"
#include "core_io.hpp"
#include "core_compute.hpp"
#include "core_scheduler.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

#define MAX(x,y) ((x)>(y)?(x):(y))
#define MIN(x,y) ((x)<(y)?(x):(y))

#include <models/yolov2/yolov2_acc_pragmas.h>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

namespace {
constexpr int kMaxSeChannels = 1024;
constexpr int kMaxSeHidden = 256;
constexpr int kTseStreamTileHMax = 7;
constexpr int kTseStreamTileWMax = Tc;

int align_feature_width(int width)
{
    int aligned = (width >> 3) << 3;
    if (width & 0x7) {
        aligned += 8;
    }
    return aligned;
}

#ifdef INT16_MODE
int unpack_q_low(int packed)
{
    return static_cast<int16_t>(packed & 0xFFFF);
}

int unpack_q_high(int packed)
{
    return static_cast<int16_t>((packed >> 16) & 0xFFFF);
}

IO_Dtype clamp_int16(float value)
{
    if (value > 32767.0f) value = 32767.0f;
    if (value < -32768.0f) value = -32768.0f;
    return static_cast<IO_Dtype>(std::lrint(value));
}
#endif

IO_Dtype apply_leaky_output(IO_Dtype value, bool is_nl)
{
#ifdef INT16_MODE
    int32_t tmp = static_cast<int32_t>(value);
    if (is_nl && tmp < 0) {
        tmp = tmp / 10;
    }
    if (tmp > 32767) tmp = 32767;
    if (tmp < -32768) tmp = -32768;
    return static_cast<IO_Dtype>(tmp);
#else
    return (is_nl && value < static_cast<IO_Dtype>(0)) ? static_cast<IO_Dtype>(value * 0.1f) : value;
#endif
}

void store_tse_stream_tile_chunk(IO_Dtype output_buffer[Tm][Tr][Tc],
                                 IO_Dtype tile_buffer[kMaxSeChannels][kTseStreamTileHMax][kTseStreamTileWMax],
                                 int m, int TM_MIN, int TR_MIN, int TC_MIN,
                                 bool is_nl, bool write_flag)
{
    if (!write_flag) {
        return;
    }

    assert(m >= 0);
    assert(m + TM_MIN <= kMaxSeChannels);
    assert(TM_MIN > 0 && TM_MIN <= Tm);
    assert(TR_MIN > 0 && TR_MIN <= kTseStreamTileHMax);
    assert(TC_MIN > 0 && TC_MIN <= kTseStreamTileWMax);

    for (int tm = 0; tm < TM_MIN; ++tm) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=Tm)
        for (int tr = 0; tr < TR_MIN; ++tr) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kTseStreamTileHMax)
            for (int tc = 0; tc < TC_MIN; ++tc) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kTseStreamTileWMax)
HLS_PRAGMA(HLS PIPELINE II=1)
                tile_buffer[m + tm][tr][tc] = apply_leaky_output(output_buffer[tm][tr][tc], is_nl);
            }
        }
    }
}

void apply_tse_stream_tile(IO_Dtype tile_buffer[kMaxSeChannels][kTseStreamTileHMax][kTseStreamTileWMax],
                           IO_Dtype *Output, IO_Dtype *Weight, IO_Dtype *Beta,
                           int channels, int hidden, int output_w, int output_h,
                           int r, int c, int TR_MIN, int TC_MIN,
                           int q0, int qa_in, int q1)
{
    assert(Output != nullptr);
    assert(channels > 0 && channels <= kMaxSeChannels);
    assert(hidden > 0 && hidden <= kMaxSeHidden);
    assert(TR_MIN > 0 && TR_MIN <= kTseStreamTileHMax);
    assert(TC_MIN > 0 && TC_MIN <= kTseStreamTileWMax);

    const int aligned_w = align_feature_width(output_w);
    const int channel_plane = output_h * aligned_w;
    const int tile_area = TR_MIN * TC_MIN;

    static float pooled[kMaxSeChannels];
    static float excite0[kMaxSeHidden];
    static float gates[kMaxSeChannels];

    const IO_Dtype *fc1_weight = Weight;
    const IO_Dtype *fc2_weight = Weight + hidden * channels;
    const IO_Dtype *fc1_bias = Beta;
    const IO_Dtype *fc2_bias = Beta + hidden;

#ifdef INT16_MODE
    const int fc1_w_q = unpack_q_low(q0);
    const int fc1_b_q = unpack_q_high(q0);
    const int fc2_w_q = unpack_q_low(q1);
    const int fc2_b_q = unpack_q_high(q1);
    const float input_scale = std::ldexp(1.0f, -qa_in);
#endif

    for (int ch = 0; ch < channels; ++ch) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kMaxSeChannels)
        float acc = 0.0f;
        for (int tr = 0; tr < TR_MIN; ++tr) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kTseStreamTileHMax)
            for (int tc = 0; tc < TC_MIN; ++tc) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kTseStreamTileWMax)
#ifdef INT16_MODE
                acc += static_cast<float>(tile_buffer[ch][tr][tc]) * input_scale;
#else
                acc += static_cast<float>(tile_buffer[ch][tr][tc]);
#endif
            }
        }
        pooled[ch] = acc / static_cast<float>(tile_area);
    }

    for (int h = 0; h < hidden; ++h) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kMaxSeHidden)
#ifdef INT16_MODE
        float acc = static_cast<float>(fc1_bias[h]) * std::ldexp(1.0f, -fc1_b_q);
#else
        float acc = static_cast<float>(fc1_bias[h]);
#endif
        const IO_Dtype *row_w = fc1_weight + static_cast<size_t>(h) * channels;
        for (int ch = 0; ch < channels; ++ch) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kMaxSeChannels)
#ifdef INT16_MODE
            const float w = static_cast<float>(row_w[ch]) * std::ldexp(1.0f, -fc1_w_q);
#else
            const float w = static_cast<float>(row_w[ch]);
#endif
            acc += pooled[ch] * w;
        }
        excite0[h] = (acc > 0.0f) ? acc : 0.0f;
    }

    for (int ch = 0; ch < channels; ++ch) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kMaxSeChannels)
#ifdef INT16_MODE
        float acc = static_cast<float>(fc2_bias[ch]) * std::ldexp(1.0f, -fc2_b_q);
#else
        float acc = static_cast<float>(fc2_bias[ch]);
#endif
        const IO_Dtype *row_w = fc2_weight + static_cast<size_t>(ch) * hidden;
        for (int h = 0; h < hidden; ++h) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kMaxSeHidden)
#ifdef INT16_MODE
            const float w = static_cast<float>(row_w[h]) * std::ldexp(1.0f, -fc2_w_q);
#else
            const float w = static_cast<float>(row_w[h]);
#endif
            acc += excite0[h] * w;
        }
        gates[ch] = 1.0f / (1.0f + std::exp(-acc));
    }

    for (int ch = 0; ch < channels; ++ch) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kMaxSeChannels)
        IO_Dtype *channel_out = Output + ch * channel_plane;
        const float gate = gates[ch];
        for (int tr = 0; tr < TR_MIN; ++tr) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kTseStreamTileHMax)
            IO_Dtype *row_out = channel_out + (r + tr) * aligned_w + c;
            for (int tc = 0; tc < TC_MIN; ++tc) {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=kTseStreamTileWMax)
#ifdef INT16_MODE
                const float value = static_cast<float>(tile_buffer[ch][tr][tc]) * input_scale * gate;
                row_out[tc] = clamp_int16(std::ldexp(value, qa_in));
#else
                row_out[tc] = static_cast<IO_Dtype>(static_cast<float>(tile_buffer[ch][tr][tc]) * gate);
#endif
            }
        }
    }
}

void tse_layer_yolo2(IO_Dtype *Input, IO_Dtype *Output, IO_Dtype *Weight, IO_Dtype *Beta,
                     int channels, int hidden, int input_w, int input_h,
                     int tile_h, int tile_w, int q0, int qa_in, int q1, bool copy_input)
{
    assert(channels > 0 && channels <= kMaxSeChannels);
    assert(hidden > 0 && hidden <= kMaxSeHidden);

    const int aligned_w = align_feature_width(input_w);
    const int channel_plane = input_h * aligned_w;
    const int resolved_tile_h = (tile_h > 0 && tile_h < input_h) ? tile_h : input_h;
    const int resolved_tile_w = (tile_w > 0 && tile_w < input_w) ? tile_w : input_w;

    static float pooled[kMaxSeChannels];
    static float excite0[kMaxSeHidden];
    static float gates[kMaxSeChannels];

    const IO_Dtype *fc1_weight = Weight;
    const IO_Dtype *fc2_weight = Weight + hidden * channels;
    const IO_Dtype *fc1_bias = Beta;
    const IO_Dtype *fc2_bias = Beta + hidden;

#ifdef INT16_MODE
    const int fc1_w_q = unpack_q_low(q0);
    const int fc1_b_q = unpack_q_high(q0);
    const int fc2_w_q = unpack_q_low(q1);
    const int fc2_b_q = unpack_q_high(q1);
    const float input_scale = std::ldexp(1.0f, -qa_in);
#endif

    if (copy_input) {
        std::memcpy(Output, Input, static_cast<size_t>(channels) * channel_plane * sizeof(IO_Dtype));
    }

    for (int ty = 0; ty < input_h; ty += resolved_tile_h) {
        const int tile_end_y = MIN(ty + resolved_tile_h, input_h);
        for (int tx = 0; tx < input_w; tx += resolved_tile_w) {
            const int tile_end_x = MIN(tx + resolved_tile_w, input_w);
            const int tile_area = (tile_end_y - ty) * (tile_end_x - tx);

            for (int c = 0; c < channels; ++c) {
                float acc = 0.0f;
                const IO_Dtype *channel_in = Input + c * channel_plane;
                for (int y = ty; y < tile_end_y; ++y) {
                    const IO_Dtype *row = channel_in + y * aligned_w;
                    for (int x = tx; x < tile_end_x; ++x) {
#ifdef INT16_MODE
                        acc += static_cast<float>(row[x]) * input_scale;
#else
                        acc += static_cast<float>(row[x]);
#endif
                    }
                }
                pooled[c] = acc / static_cast<float>(tile_area);
            }

            for (int h = 0; h < hidden; ++h) {
#ifdef INT16_MODE
                float acc = static_cast<float>(fc1_bias[h]) * std::ldexp(1.0f, -fc1_b_q);
#else
                float acc = static_cast<float>(fc1_bias[h]);
#endif
                const IO_Dtype *row_w = fc1_weight + static_cast<size_t>(h) * channels;
                for (int c = 0; c < channels; ++c) {
#ifdef INT16_MODE
                    const float w = static_cast<float>(row_w[c]) * std::ldexp(1.0f, -fc1_w_q);
#else
                    const float w = static_cast<float>(row_w[c]);
#endif
                    acc += pooled[c] * w;
                }
                excite0[h] = (acc > 0.0f) ? acc : 0.0f;
            }

            for (int c = 0; c < channels; ++c) {
#ifdef INT16_MODE
                float acc = static_cast<float>(fc2_bias[c]) * std::ldexp(1.0f, -fc2_b_q);
#else
                float acc = static_cast<float>(fc2_bias[c]);
#endif
                const IO_Dtype *row_w = fc2_weight + static_cast<size_t>(c) * hidden;
                for (int h = 0; h < hidden; ++h) {
#ifdef INT16_MODE
                    const float w = static_cast<float>(row_w[h]) * std::ldexp(1.0f, -fc2_w_q);
#else
                    const float w = static_cast<float>(row_w[h]);
#endif
                    acc += excite0[h] * w;
                }
                gates[c] = 1.0f / (1.0f + std::exp(-acc));
            }

            for (int c = 0; c < channels; ++c) {
                const float gate = gates[c];
                const IO_Dtype *channel_in = Input + c * channel_plane;
                IO_Dtype *channel_out = Output + c * channel_plane;
                for (int y = ty; y < tile_end_y; ++y) {
                    const IO_Dtype *row_in = channel_in + y * aligned_w;
                    IO_Dtype *row_out = channel_out + y * aligned_w;
                    for (int x = tx; x < tile_end_x; ++x) {
#ifdef INT16_MODE
                        const float value = static_cast<float>(row_in[x]) * input_scale * gate;
                        row_out[x] = clamp_int16(std::ldexp(value, qa_in));
#else
                        row_out[x] = static_cast<IO_Dtype>(static_cast<float>(row_in[x]) * gate);
#endif
                    }
                }
            }
        }
    }
}
} // namespace

void YOLO2_FPGA(IO_Dtype *Input, IO_Dtype *Output, IO_Dtype *Weight, IO_Dtype *Beta, int IFM_num, int OFM_num,
                int Ksize, int Kstride,
                int Input_w, int Input_h, int Output_w, int Output_h, int Padding, bool IsNL, bool IsBN,
                int TM, int TN, int TR, int TC,
                int OFM_num_bound, int mLoopsxTM, int mLoops_a1xTM, int LayerType,
                int Qw, int Qa_in, int Qa_out, int Qb,
                int FusedWeightOffset, int FusedBetaOffset,
                int SeWeightOffset, int SeBetaOffset,
                int SeHidden, int SeQ0, int SeQ1,
                int TseTileH, int TseTileW)
{
// Depth values for co-simulation (in 32-bit words):
// Input: max 416*416*3 = 519,168 words (~2MB)
// Output: max 416*416*32 = 5,537,792 words (~22MB for early layers)
// Weight: max ~50M words (~200MB total)
// Beta: max ~10K words (~40KB)
// Using conservative values that match actual usage
// Depths match actual maxima (32-bit words), no extra margin:
// Input: mem_len = 416*416*32 + 208*208*32 = 6,922,240 words
// Output: layer0 = 416*416*32 = 5,537,792 words
// Weight: weights_reorg.bin = 50,941,792 words
// Beta: bias.bin = 10,761 words
HLS_PRAGMA(HLS INTERFACE m_axi depth=6922240  port=Input    offset=slave bundle=DATA_BUS_IN  num_read_outstanding=4 num_write_outstanding=4 max_read_burst_length=64 max_write_burst_length=64)
HLS_PRAGMA(HLS INTERFACE m_axi depth=5537792  port=Output   offset=slave bundle=DATA_BUS_OUT num_read_outstanding=4 num_write_outstanding=4 max_read_burst_length=64 max_write_burst_length=64)
HLS_PRAGMA(HLS INTERFACE m_axi depth=104857600 port=Weight offset=slave bundle=DATA_BUS1    num_read_outstanding=4 max_read_burst_length=128)
HLS_PRAGMA(HLS INTERFACE m_axi depth=16384     port=Beta   offset=slave bundle=DATA_BUS1    num_read_outstanding=4 max_read_burst_length=128)

HLS_PRAGMA(HLS INTERFACE s_axilite register port=return bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=IFM_num bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=OFM_num bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Ksize bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Kstride bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Input_w bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Input_h bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Output_w bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Output_h bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Padding bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=IsNL bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=IsBN bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=TM bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=TN bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=TR bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=TC bundle=CTRL_BUS)

HLS_PRAGMA(HLS INTERFACE s_axilite register port=OFM_num_bound bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=mLoopsxTM bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=mLoops_a1xTM bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=LayerType bundle=CTRL_BUS)

HLS_PRAGMA(HLS INTERFACE s_axilite register port=Input bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Output bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Weight bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=Beta bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=FusedWeightOffset bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=FusedBetaOffset bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=SeWeightOffset bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=SeBetaOffset bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=SeHidden bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=SeQ0 bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=SeQ1 bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=TseTileH bundle=CTRL_BUS)
HLS_PRAGMA(HLS INTERFACE s_axilite register port=TseTileW bundle=CTRL_BUS)

    if (LayerType == 4) {
        // The stream-buffer experiment only synthesizes the fused conv+TSE path.
        // Keeping the standalone TSE path would duplicate attention hardware that
        // is unused by the current cfg/runtime schedule.
        assert(false && "standalone TSE disabled in stream-buffer fused build");
        return;
    }

    const bool fused_conv_tse = (LayerType == 6);
    if (fused_conv_tse) {
        assert((SeHidden > 0)&&(SeHidden <= kMaxSeHidden));
        assert((OFM_num > 0)&&(OFM_num <= kMaxSeChannels));
        assert((FusedWeightOffset >= 0)&&(FusedBetaOffset >= 0));
        assert((SeWeightOffset >= 0)&&(SeBetaOffset >= 0));
        assert((TseTileH > 0)&&(TseTileH <= 1024));
        assert((TseTileW > 0)&&(TseTileW <= 1024));
    }

    assert((OFM_num > 0)&&(OFM_num <= 2048));
    assert((IFM_num > 0)&&(IFM_num <= 2048));
    assert((Kstride > 0)&&(Kstride <= S));
    assert((Ksize > 0)&&(Ksize <= K));
    assert((Input_w > 0)&&(Input_w <= 1024));
    assert((Input_h > 0)&&(Input_h <= 1024));
    assert((Output_w > 0)&&(Output_w <= 1024));
    assert((Output_h > 0)&&(Output_h <= 1024));
    assert((Padding >= 0)&&(Padding <= 4));//maybe
    assert((TM > 0)&&(TM <= Tm));
    assert((TN >= 0)&&(TN <= Tn));
    assert((TR > 0)&&(TR <= Tr));
    assert((TC > 0)&&(TC <= Tc));

    const int ScheduleTR = fused_conv_tse ? MIN(TR, TseTileH) : TR;
    const int ScheduleTC = fused_conv_tse ? MIN(TC, TseTileW) : TC;
    assert((ScheduleTR > 0)&&(ScheduleTR <= Tr));
    assert((ScheduleTC > 0)&&(ScheduleTC <= Tc));
    if (fused_conv_tse) {
        assert(ScheduleTR <= kTseStreamTileHMax);
        assert(ScheduleTC <= kTseStreamTileWMax);
    }

    uint16_t IW_align_256b = (Input_w >> 3) << 3;
    if(Input_w & 0x7)
        IW_align_256b += 8;
    uint16_t OW_align_256b = (Output_w >> 3) << 3;
    if(Output_w & 0x7)
        OW_align_256b += 8;

    const int OHxOW = Output_h*OW_align_256b;
    const int TRow = (ScheduleTR-1)*Kstride+Ksize;
    const int TCol = (ScheduleTC-1)*Kstride+Ksize;
    const int IHxIW   = Input_h*IW_align_256b;
    const int KxK = Ksize*Ksize;
    const int IFM_numxKxK = IFM_num*KxK;
    IO_Dtype *conv_weight_ptr = fused_conv_tse ? (Weight + FusedWeightOffset) : Weight;
    IO_Dtype *conv_beta_ptr = fused_conv_tse ? (Beta + FusedBetaOffset) : Beta;
    const int compute_layer_type = fused_conv_tse ? 0 : LayerType;

    static IO_Dtype input_buffer0[Tn][OnChipIB_Height][OnChipIB_Width];
HLS_PRAGMA(HLS ARRAY_PARTITION variable=input_buffer0 complete dim=1)
    static IO_Dtype input_buffer1[Tn][OnChipIB_Height][OnChipIB_Width];
HLS_PRAGMA(HLS ARRAY_PARTITION variable=input_buffer1 complete dim=1)
    static IO_Dtype output_buffer[Tm][Tr][Tc];
HLS_PRAGMA(HLS ARRAY_PARTITION variable=output_buffer cyclic factor=8 dim=1)
HLS_PRAGMA(HLS BIND_STORAGE variable=output_buffer type=RAM_S2P impl=bram)
    static IO_Dtype output_buffer1[Tm][Tr][Tc];
HLS_PRAGMA(HLS ARRAY_PARTITION variable=output_buffer1 cyclic factor=8 dim=1)
HLS_PRAGMA(HLS BIND_STORAGE variable=output_buffer1 type=RAM_S2P impl=bram)
    static IO_Dtype tse_stream_tile[kMaxSeChannels][kTseStreamTileHMax][kTseStreamTileWMax];
HLS_PRAGMA(HLS BIND_STORAGE variable=tse_stream_tile type=RAM_T2P impl=bram)
    static IO_Dtype beta_buffer[MAX_BETA_LENGTH];

/////////////////////////////////param
    int r, c, m;
    int TM_MIN,TR_MIN,TC_MIN;
///////////////////////////////////////

    int m0[1], m1[1];
    int TM_MIN0[1], TM_MIN1[1];
    bool pingpongm;

    if(compute_layer_type==0)
        memcpy(beta_buffer,conv_beta_ptr, OFM_num*sizeof(IO_Dtype));

    for(r = 0; r < Output_h; r += ScheduleTR)
    {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=1024)
        TR_MIN = MIN(ScheduleTR,Output_h-r);
        for(c = 0; c < Output_w; c += ScheduleTC)
        {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=1024)
            TC_MIN = MIN(ScheduleTC,Output_w-c);
            pingpongm = 0;
            for(m = 0; m < OFM_num_bound; m += TM)
            {
DO_PRAGMA(HLS LOOP_TRIPCOUNT min=1 max=2048)
                TM_MIN = MIN(TM, OFM_num-m);
                bool Mne0 = (m!=0);
                bool Mne1 = (m!=TM);
                bool MnemLps = (m!=mLoopsxTM);
                bool MneMLps_a1 = (m!=mLoops_a1xTM);
                bool input_flag = (LayerType && !fused_conv_tse) ? MnemLps&&MneMLps_a1: MnemLps;
                bool process_flag = (LayerType && !fused_conv_tse) ? Mne0&&MneMLps_a1 : MnemLps;
                bool write_flag = (LayerType && !fused_conv_tse) ? Mne0&&Mne1 : Mne0;

                if(pingpongm==0)
                {
                    intra_pingpong_wrapper(Input,conv_weight_ptr,output_buffer1,beta_buffer,input_buffer0,input_buffer1,
                                    IFM_num, Input_w, IW_align_256b, Input_h, OFM_num, Ksize, Kstride,
                                    r, c, m, TM_MIN, TR_MIN, TC_MIN, TN, TRow, TCol, Padding,IHxIW,KxK,IFM_numxKxK,compute_layer_type,TM, m1,TM_MIN1, pingpongm, input_flag, process_flag,
                                    Qw, Qa_in, Qa_out, Qb);

                    if (fused_conv_tse) {
                        if (write_flag) {
                            store_tse_stream_tile_chunk(output_buffer, tse_stream_tile, m0[0], TM_MIN0[0], TR_MIN, TC_MIN, IsNL, true);
                        }
                    } else {
                        write_back_output_reorg(output_buffer,Output, r, c, m0[0],OW_align_256b,Output_h, TM_MIN0[0], TR_MIN, TC_MIN, OHxOW, IsNL, write_flag);
                    }
                    pingpongm = 1;
                }else
                {
                    intra_pingpong_wrapper(Input,conv_weight_ptr,output_buffer,beta_buffer,input_buffer0,input_buffer1,
                                    IFM_num, Input_w, IW_align_256b, Input_h, OFM_num, Ksize, Kstride,
                                    r, c, m, TM_MIN, TR_MIN, TC_MIN, TN, TRow, TCol, Padding,IHxIW,KxK,IFM_numxKxK,compute_layer_type,TM, m0,TM_MIN0, pingpongm, input_flag, process_flag,
                                    Qw, Qa_in, Qa_out, Qb);

                    if (fused_conv_tse) {
                        if (write_flag) {
                            store_tse_stream_tile_chunk(output_buffer1, tse_stream_tile, m1[0], TM_MIN1[0], TR_MIN, TC_MIN, IsNL, true);
                        }
                    } else {
                        write_back_output_reorg(output_buffer1,Output, r, c, m1[0],OW_align_256b,Output_h, TM_MIN1[0], TR_MIN, TC_MIN, OHxOW, IsNL, write_flag);
                    }
                    pingpongm = 0;
                }

            }
            if (fused_conv_tse) {
                apply_tse_stream_tile(tse_stream_tile, Output,
                                      Weight + SeWeightOffset,
                                      Beta + SeBetaOffset,
                                      OFM_num, SeHidden, Output_w, Output_h,
                                      r, c, TR_MIN, TC_MIN,
                                      SeQ0, Qa_out, SeQ1);
            }
        }
    }
}

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

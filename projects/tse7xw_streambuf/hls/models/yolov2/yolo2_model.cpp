#include "yolo2_accel.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core_scheduler.hpp"
#include "core_io.hpp"
#include "core_compute.hpp"
#include "model_config.hpp"
#include <core/precision.hpp>

#ifndef __SYNTHESIS__
// Include full definitions for CPU build (not needed for HLS synthesis)
#include <core/yolo.h>
#endif

#include <vector>
#include <string>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <limits>
#include <array>
#ifndef __SYNTHESIS__
#include <fstream>
#include <iomanip>
#endif

template <typename T>
std::vector<T> read_binary(const std::string &path);

#ifndef __SYNTHESIS__
static void dump_float_array_text(const char *path, const float *data, size_t count)
{
    if (!path || !path[0] || !data || count == 0) {
        return;
    }

    FILE *fp = std::fopen(path, "w");
    if (!fp) {
        std::fprintf(stderr, "Warning: cannot open dump file %s\n", path);
        return;
    }

    for (size_t i = 0; i < count; ++i) {
        std::fprintf(fp, "%.9g\n", data[i]);
    }

    std::fclose(fp);
    std::printf("Dumped %zu floats to %s\n", count, path);
}

static const char *layer_type_name(LAYER_TYPE type)
{
    switch (type) {
        case CONVOLUTIONAL: return "conv";
        case MAXPOOL: return "maxpool";
        case ROUTE: return "route";
        case REORG: return "reorg";
        case REGION: return "region";
        case SE: return "se";
        case TSE: return "tse";
        default: return "other";
    }
}

static void dump_layer_stats_line(std::ofstream &out, int idx, LAYER_TYPE type,
                                  const IO_Dtype *data, int channels, int height, int width)
{
    if (!out || !data || channels <= 0 || height <= 0 || width <= 0) {
        return;
    }

    int aligned_w = (width >> 3) << 3;
    if (width & 0x7) {
        aligned_w += 8;
    }
    double sum = 0.0;
    double sum_sq = 0.0;
    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    long long count = 0;

    for (int c = 0; c < channels; ++c) {
        const IO_Dtype *plane = data + static_cast<size_t>(c) * height * aligned_w;
        for (int y = 0; y < height; ++y) {
            const IO_Dtype *row = plane + static_cast<size_t>(y) * aligned_w;
            for (int x = 0; x < width; ++x) {
                const float v = static_cast<float>(row[x]);
                min_v = std::min(min_v, v);
                max_v = std::max(max_v, v);
                sum += static_cast<double>(v);
                sum_sq += static_cast<double>(v) * static_cast<double>(v);
                ++count;
            }
        }
    }

    const double mean = sum / static_cast<double>(count);
    const double var = std::max(0.0, sum_sq / static_cast<double>(count) - mean * mean);

    out << idx << ',' << layer_type_name(type) << ',' << channels << ',' << height << ','
        << width << ',' << aligned_w << ',' << count << ',' << std::setprecision(9)
        << min_v << ',' << max_v << ',' << mean << ',' << std::sqrt(var);

    const int sample_limit = 16;
    int emitted = 0;
    out << ",\"";
    for (int c = 0; c < channels && emitted < sample_limit; ++c) {
        const IO_Dtype *plane = data + static_cast<size_t>(c) * height * aligned_w;
        for (int y = 0; y < height && emitted < sample_limit; ++y) {
            const IO_Dtype *row = plane + static_cast<size_t>(y) * aligned_w;
            for (int x = 0; x < width && emitted < sample_limit; ++x) {
                if (emitted) {
                    out << ';';
                }
                out << std::setprecision(9) << static_cast<float>(row[x]);
                ++emitted;
            }
        }
    }
    out << "\"\n";
}
#endif

namespace {
constexpr int kMaxModelLayers = 40;

int align_feature_width(int width)
{
    int aligned = (width >> 3) << 3;
    if (width & 0x7) {
        aligned += 8;
    }
    return aligned;
}

std::string weights_path(const char *filename)
{
    const char *base = std::getenv("YOLO2_WEIGHTS_DIR");
    const std::string dir = (base && base[0]) ? std::string(base) : std::string("weights");
    if (dir.empty()) {
        return std::string(filename);
    }

    const char last = dir.back();
    if (last == '/' || last == '\\') {
        return dir + filename;
    }
    return dir + "/" + filename;
}

struct TailLayout {
    int route_source_idx = -1;
    int route_conv_idx = -1;
    int reorg_idx = -1;
    int concat_route_idx = -1;
    int fuse_conv_idx = -1;
    int tail_se_idx = -1;
    int pred_conv_idx = -1;
    int region_idx = -1;
    int skip_q_layer_idx = -1;
};

int find_next_layer_of_type(const network *net, int start_idx, LAYER_TYPE type)
{
    if (!net) {
        return -1;
    }
    for (int i = start_idx; i < net->n; ++i) {
        if (net->layers[i].type == type) {
            return i;
        }
    }
    return -1;
}

TailLayout infer_tail_layout(const network *net)
{
    TailLayout layout;
    if (!net) {
        throw std::runtime_error("network is null");
    }

    for (int i = 18; i < net->n; ++i) {
        if (net->layers[i].type == ROUTE && net->layers[i].n == 1) {
            layout.route_source_idx = i;
            break;
        }
    }
    if (layout.route_source_idx < 0) {
        throw std::runtime_error("failed to infer route-source layer");
    }

    layout.route_conv_idx = find_next_layer_of_type(net, layout.route_source_idx + 1, CONVOLUTIONAL);
    layout.reorg_idx = find_next_layer_of_type(net, layout.route_conv_idx + 1, REORG);
    layout.concat_route_idx = find_next_layer_of_type(net, layout.reorg_idx + 1, ROUTE);
    layout.fuse_conv_idx = find_next_layer_of_type(net, layout.concat_route_idx + 1, CONVOLUTIONAL);
    if (layout.route_conv_idx < 0 || layout.reorg_idx < 0 || layout.concat_route_idx < 0 || layout.fuse_conv_idx < 0) {
        throw std::runtime_error("failed to infer post-backbone late-stage layout");
    }

    int pred_search_idx = layout.fuse_conv_idx + 1;
    if (pred_search_idx < net->n && net->layers[pred_search_idx].type == TSE) {
        layout.tail_se_idx = pred_search_idx;
        pred_search_idx = layout.tail_se_idx + 1;
    }

    layout.pred_conv_idx = find_next_layer_of_type(net, pred_search_idx, CONVOLUTIONAL);
    layout.region_idx = find_next_layer_of_type(net, layout.pred_conv_idx + 1, REGION);
    if (layout.pred_conv_idx < 0 || layout.region_idx < 0) {
        throw std::runtime_error("failed to infer prediction/region tail");
    }

    layout.skip_q_layer_idx = layout.route_source_idx - 1;
    const layer &route = net->layers[layout.concat_route_idx];
    if (route.n >= 2 && route.input_layers) {
        layout.skip_q_layer_idx = route.input_layers[1];
    }
    if (layout.skip_q_layer_idx < 0 || layout.skip_q_layer_idx >= net->n) {
        throw std::runtime_error("failed to infer skip branch layer for Q alignment");
    }

    return layout;
}

void generate_iofm_offset(IO_Dtype* in_ptr[kMaxModelLayers], IO_Dtype* out_ptr[kMaxModelLayers], IO_Dtype *Memory_buf, network *net, const ModelConfig &cfg)
{
    IO_Dtype *Memory_top = Memory_buf+512;
    IO_Dtype *Memory_bottom = Memory_top + cfg.mem_len;
    const TailLayout layout = infer_tail_layout(net);
    const int lower_scratch_offset = cfg.route16_len + cfg.conv24_len + cfg.conv27_len;
    IO_Dtype *deep_branch_preserve = Memory_bottom - cfg.route16_len - cfg.conv24_len;
    IO_Dtype *deep_branch_scratch = deep_branch_preserve - cfg.conv24_len;

    for (int i = 0; i < kMaxModelLayers; ++i) {
        in_ptr[i] = nullptr;
        out_ptr[i] = nullptr;
    }

    for(int x=0;x<18;x++)
    {
        int out_w = net->layers[x].out_w;
        int out_w_align_256b = align_feature_width(out_w);

        if(x%2==0)
        {
            in_ptr[x] = Memory_top;
            out_ptr[x] = Memory_bottom - net->layers[x].out_c *  net->layers[x].out_h * out_w_align_256b;
        }
        else
        {
            in_ptr[x] = out_ptr[x-1];
            out_ptr[x] = Memory_top;
        }
    }

    const int deep_branch_idx = layout.route_source_idx - 1;
    int late_slot = 0;
    for(int x=18;x<layout.route_source_idx;x++)
    {
        in_ptr[x] = (x == 18) ? Memory_top : out_ptr[x - 1];
        if (net->layers[x].type == TSE &&
            x > 18 &&
            net->layers[x - 1].type == CONVOLUTIONAL) {
            out_ptr[x] = out_ptr[x - 1];
            continue;
        }
        if (x == deep_branch_idx) {
            out_ptr[x] = deep_branch_preserve;
        } else {
            out_ptr[x] = (late_slot % 2 == 0) ? deep_branch_scratch : Memory_top;
        }
        late_slot++;
    }

    in_ptr[layout.route_conv_idx] = Memory_bottom - cfg.route16_len;
    out_ptr[layout.route_conv_idx] = Memory_top;

    in_ptr[layout.reorg_idx] = Memory_top;
    out_ptr[layout.reorg_idx] = Memory_bottom - lower_scratch_offset;

    in_ptr[layout.concat_route_idx] = out_ptr[layout.reorg_idx];
    out_ptr[layout.concat_route_idx] = Memory_top;

    in_ptr[layout.fuse_conv_idx] = out_ptr[layout.reorg_idx];
    out_ptr[layout.fuse_conv_idx] = Memory_top;

    if (layout.tail_se_idx >= 0) {
        in_ptr[layout.tail_se_idx] = Memory_top;
        out_ptr[layout.tail_se_idx] = Memory_bottom - lower_scratch_offset;

        in_ptr[layout.pred_conv_idx] = out_ptr[layout.tail_se_idx];
        out_ptr[layout.pred_conv_idx] = Memory_bottom - (net->layers[layout.pred_conv_idx].outputs + cfg.detection_workspace);
    } else {
        in_ptr[layout.pred_conv_idx] = Memory_top;
        out_ptr[layout.pred_conv_idx] = Memory_bottom - (net->layers[layout.pred_conv_idx].outputs + cfg.detection_workspace);
    }

    in_ptr[layout.region_idx] = out_ptr[layout.pred_conv_idx];
}

void reorg_cpu(IO_Dtype *x, int w, int h, int c, int stride, IO_Dtype *out)
{
    int out_c = c/(stride*stride);

    for(int k = 0; k < c; ++k){
        for(int j = 0; j < h; ++j){
            for(int i = 0; i < w; ++i){
                int in_index  = i + w*(j + h*k);
                int c2 = k % out_c;
                int offset = k / out_c;
                int w2 = i*stride + offset % stride;
                int h2 = j*stride + offset / stride;
                int out_index = w2 + w*stride*(h2 + h*stride*c2);
                out[in_index] = x[out_index];
            }
        }
    }
}

struct SEPack {
    bool present = false;
    int channels = 0;
    int hidden = 0;
    std::vector<IO_Dtype> weights;
    std::vector<IO_Dtype> bias;
    std::array<int32_t, 4> q{{0, 0, 0, 0}};
};

SEPack load_se_pack(const network *net, Precision precision)
{
    SEPack pack;
    int tse_index = -1;
    for (int i = 0; i < net->n; ++i) {
        if (net->layers[i].type == TSE) {
            tse_index = i;
            break;
        }
    }
    if (tse_index < 0) {
        return pack;
    }

    const layer &l = net->layers[tse_index];
    pack.channels = l.c;
    pack.hidden = l.se_hidden;
    const char *prefix = "tse";

    const size_t expected_fc1_w = static_cast<size_t>(pack.hidden) * pack.channels;
    const size_t expected_fc1_b = static_cast<size_t>(pack.hidden);
    const size_t expected_fc2_w = static_cast<size_t>(pack.channels) * pack.hidden;
    const size_t expected_fc2_b = static_cast<size_t>(pack.channels);

    if (precision == Precision::INT16) {
        auto weights_i16 = read_binary<int16_t>(weights_path((std::string(prefix) + "_weight_int16.bin").c_str()));
        auto bias_i16 = read_binary<int16_t>(weights_path((std::string(prefix) + "_bias_int16.bin").c_str()));
        auto q = read_binary<int32_t>(weights_path((std::string(prefix) + "_q_int16.bin").c_str()));
        pack.weights.assign(weights_i16.begin(), weights_i16.end());
        pack.bias.assign(bias_i16.begin(), bias_i16.end());
        if (q.size() != pack.q.size()) {
            throw std::runtime_error("attention int16 Q table must contain exactly 4 entries");
        }
        std::copy(q.begin(), q.end(), pack.q.begin());
        if (pack.weights.size() != expected_fc1_w + expected_fc2_w ||
            pack.bias.size() != expected_fc1_b + expected_fc2_b) {
            throw std::runtime_error("attention int16 parameter sizes do not match cfg layer dimensions");
        }
    } else {
        auto fc1_weight = read_binary<float>(weights_path((std::string(prefix) + "_fc1_weight.bin").c_str()));
        auto fc1_bias   = read_binary<float>(weights_path((std::string(prefix) + "_fc1_bias.bin").c_str()));
        auto fc2_weight = read_binary<float>(weights_path((std::string(prefix) + "_fc2_weight.bin").c_str()));
        auto fc2_bias   = read_binary<float>(weights_path((std::string(prefix) + "_fc2_bias.bin").c_str()));
        if (fc1_weight.size() != expected_fc1_w ||
            fc1_bias.size() != expected_fc1_b ||
            fc2_weight.size() != expected_fc2_w ||
            fc2_bias.size() != expected_fc2_b) {
            throw std::runtime_error("attention fp32 parameter sizes do not match cfg layer dimensions");
        }

        pack.weights.reserve(fc1_weight.size() + fc2_weight.size());
        pack.bias.reserve(fc1_bias.size() + fc2_bias.size());
        pack.weights.insert(pack.weights.end(), fc1_weight.begin(), fc1_weight.end());
        pack.weights.insert(pack.weights.end(), fc2_weight.begin(), fc2_weight.end());
        pack.bias.insert(pack.bias.end(), fc1_bias.begin(), fc1_bias.end());
        pack.bias.insert(pack.bias.end(), fc2_bias.begin(), fc2_bias.end());
    }

    pack.present = true;
    return pack;
}
} // namespace

template <typename T>
std::vector<T> read_binary(const std::string &path) {
    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Failed to open file: " + path);
    std::fseek(fp, 0, SEEK_END);
    long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (sz < 0 || sz % sizeof(T) != 0) {
        std::fclose(fp);
        throw std::runtime_error("Invalid size for file: " + path);
    }
    std::vector<T> buf(sz / sizeof(T));
    size_t rd = std::fread(buf.data(), sizeof(T), buf.size(), fp);
    std::fclose(fp);
    if (rd != buf.size()) throw std::runtime_error("Short read: " + path);
    return buf;
}

struct WeightsPack {
    std::vector<IO_Dtype> weights;
    std::vector<IO_Dtype> bias;
    std::vector<int> weight_q; // per-layer weight Q
    std::vector<int> bias_q;   // per-layer bias Q
    std::vector<int> act_q;    // per-layer activation Q (iofm_Q)
};

WeightsPack load_weights(const network *net, Precision precision) {
    const ModelConfig &cfg = yolo2_model_config();
    int conv_layers = 0;
    for (int i = 0; i < net->n; ++i) if (net->layers[i].type == CONVOLUTIONAL) conv_layers++;

    size_t expected_w = 0;
    size_t expected_b = 0;
    for (int i = 0; i < conv_layers && i < static_cast<int>(cfg.weight_offsets.size()); ++i) {
        expected_w += cfg.weight_offsets[i];
        expected_b += cfg.beta_offsets[i];
    }

    if (precision == Precision::FP32) {
        auto w = read_binary<float>(weights_path("weights_reorg.bin"));
        auto b = read_binary<float>(weights_path("bias.bin"));
        if (w.size() < expected_w) throw std::runtime_error("weights file too small");
        if (b.size() < expected_b) throw std::runtime_error("bias file too small");
        std::vector<IO_Dtype> wbuf(w.begin(), w.begin() + expected_w);
        std::vector<IO_Dtype> bbuf(b.begin(), b.begin() + expected_b);
        return {std::move(wbuf), std::move(bbuf), {}, {}, {}};
    } else {
        auto w = read_binary<int16_t>(weights_path("weights_reorg_int16.bin"));
        auto b = read_binary<int16_t>(weights_path("bias_int16.bin"));
        if (w.size() < expected_w) throw std::runtime_error("weights file too small");
        if (b.size() < expected_b) throw std::runtime_error("bias file too small");

        auto wQ = read_binary<int32_t>(weights_path("weight_int16_Q.bin"));
        auto bQ = read_binary<int32_t>(weights_path("bias_int16_Q.bin"));
        if (wQ.size() < static_cast<size_t>(conv_layers) || bQ.size() < static_cast<size_t>(conv_layers)) {
            throw std::runtime_error("Q tables too small for conv layers");
        }

        // Optional activation Q table (iofm)
        std::vector<int> act_q;
        try {
            act_q = read_binary<int32_t>(weights_path("iofm_Q.bin"));
        } catch (...) {
            act_q.clear();
        }

        std::vector<IO_Dtype> wbuf(expected_w);
        std::vector<IO_Dtype> bbuf(expected_b);

        size_t w_file_off = 0;
        size_t w_out_off = 0;
        size_t b_file_off = 0;
        size_t b_out_off = 0;
        for (int li = 0; li < conv_layers; ++li) {
            const int wlen = cfg.weight_offsets[li];
            const int blen = cfg.beta_offsets[li];

            if (w_file_off + wlen > w.size()) throw std::runtime_error("int16 weight truncated at layer " + std::to_string(li));
            if (b_out_off + blen > bbuf.size()) throw std::runtime_error("int16 bias output buffer overflow at layer " + std::to_string(li));
            if (b_file_off + blen > b.size()) throw std::runtime_error("int16 bias truncated at layer " + std::to_string(li));

            std::copy_n(w.data() + w_file_off, wlen, wbuf.data() + w_out_off);
            std::copy_n(b.data() + b_file_off, blen, bbuf.data() + b_out_off);

            // Handle per-layer padding inserted during quantization for odd counts.
            const int wpad = (wlen & 0x1) ? 1 : 0;
            const int bpad = (blen & 0x1) ? 1 : 0;

            w_file_off += wlen + wpad;
            w_out_off  += wlen;
            b_file_off += blen + bpad;
            b_out_off  += blen;
        }
        return {std::move(wbuf), std::move(bbuf), std::move(wQ), std::move(bQ), std::move(act_q)};
    }
}

void yolov2_hls_ps(network *net, const float *input, Precision precision)
{
    const ModelConfig &cfg = yolo2_model_config();

#ifdef INT16_MODE
    if (precision == Precision::FP32) {
        throw std::runtime_error("FP32 precision requested while INT16_MODE is enabled. Rebuild without INT16_MODE for FP32.");
    }
#endif

    WeightsPack wpack = load_weights(net, precision);
    SEPack se_pack = load_se_pack(net, precision);
    std::vector<IO_Dtype> fused_weight_storage;
    std::vector<IO_Dtype> fused_bias_storage;
    int attention_weight_offset = 0;
    int attention_bias_offset = 0;
    IO_Dtype *Weight_buf = wpack.weights.data();
    IO_Dtype *Beta_buf   = wpack.bias.data();
    if (se_pack.present) {
        attention_weight_offset = static_cast<int>(wpack.weights.size());
        attention_bias_offset = static_cast<int>(wpack.bias.size());
        fused_weight_storage.reserve(wpack.weights.size() + se_pack.weights.size());
        fused_weight_storage.insert(fused_weight_storage.end(), wpack.weights.begin(), wpack.weights.end());
        fused_weight_storage.insert(fused_weight_storage.end(), se_pack.weights.begin(), se_pack.weights.end());
        fused_bias_storage.reserve(wpack.bias.size() + se_pack.bias.size());
        fused_bias_storage.insert(fused_bias_storage.end(), wpack.bias.begin(), wpack.bias.end());
        fused_bias_storage.insert(fused_bias_storage.end(), se_pack.bias.begin(), se_pack.bias.end());
        Weight_buf = fused_weight_storage.data();
        Beta_buf = fused_bias_storage.data();
    }

//leave some memories for overflow, because the load_module will load extra pixels near boundary for padding
    IO_Dtype *Memory_buf = (IO_Dtype*)calloc(cfg.mem_len+512*2,sizeof(IO_Dtype));
    if (!Memory_buf || !Weight_buf || !Beta_buf) {
        printf("Allocation failed in yolov2_hls_ps\n");
        return;
    }
    IO_Dtype *Memory_top = Memory_buf + 512;
    IO_Dtype *Memory_bottom = Memory_top + cfg.mem_len;
    IO_Dtype* in_ptr[kMaxModelLayers];
    IO_Dtype* out_ptr[kMaxModelLayers];
    IO_Dtype* tmp_ptr_f0 = nullptr;
    generate_iofm_offset( in_ptr, out_ptr, Memory_buf, net, cfg);

    const int input_elems = 416*416*3;
    std::vector<IO_Dtype> input_q;
    const IO_Dtype *input_data = nullptr;
    if (precision == Precision::INT16) {
        if (wpack.act_q.empty()) {
            throw std::runtime_error("Activation Q table (iofm_Q.bin) is required for int16 inference.");
        }
        const int q_in = wpack.act_q.front();
        const float scale = std::ldexp(1.0f, q_in);
        input_q.resize(input_elems);
        for (int idx = 0; idx < input_elems; ++idx) {
            float v = input[idx] * scale;
            if (v > 32767.f) v = 32767.f;
            if (v < -32768.f) v = -32768.f;
            int64_t q = static_cast<int64_t>(std::llround(v));
            if (q > 32767) q = 32767;
            if (q < -32768) q = -32768;
            input_q[idx] = static_cast<IO_Dtype>(q);
        }
        input_data = input_q.data();
    } else {
        input_data = reinterpret_cast<const IO_Dtype *>(input);
    }

    memcpy(in_ptr[0], input_data, input_elems*sizeof(IO_Dtype));//416x416x3 input_pic

    const int region_len = 13*16*425;
    std::vector<IO_Dtype> region_buf(region_len, 0);
    std::vector<IO_Dtype> region_buf2(region_len, 0);

    int offset_index = 0;
    int woffset = 0;
    int boffset = 0;
    int TR,TC,TM,TN;
    int output_w,output_h;
    int mLoops;
    int current_Qa = (!wpack.act_q.empty()) ? wpack.act_q.front() : 0;
    int route24_q = 0;
    int pending_route_q = -1;
    const TailLayout layout = infer_tail_layout(net);
    const int deep_branch_idx = layout.route_source_idx - 1;

#ifndef __SYNTHESIS__
    std::ofstream layer_stats;
    const char *layer_stats_path = std::getenv("YOLO2_DUMP_LAYER_STATS");
    if (layer_stats_path && layer_stats_path[0]) {
        layer_stats.open(layer_stats_path);
        if (layer_stats) {
            layer_stats << "layer,type,c,h,w,aligned_w,count,min,max,mean,std,samples\n";
            dump_layer_stats_line(layer_stats, -1, CONVOLUTIONAL, in_ptr[0], 3, 416, 416);
        } else {
            std::fprintf(stderr, "Warning: cannot open layer stats file %s\n", layer_stats_path);
        }
    }
#endif

    for(int i = 0; i < net->n; ++i)
    {
        layer l = net->layers[i];
        switch(l.type)
        {
            case CONVOLUTIONAL: {
                output_w = (l.w - l.size + 2*l.pad)/l.stride + 1;
                output_h = (l.h - l.size + 2*l.pad)/l.stride + 1;

                TR = std::min(((OnChipIB_Height-l.size)/l.stride+1),Tr);//keep Kstride>=1
                TR = std::min(output_h,TR);
                TC = std::min(((OnChipIB_Width-l.size)/l.stride+1),Tc);
                TC = std::min(output_w,TC);
                TM = std::min(l.n,Tm);
                TN = std::min(l.c,Tn);
                mLoops = (int)ceil(((float)l.n)/TM);

                int Qw = 0, Qb = 0, Qa_in = 0, Qa_out = 0;
                if (precision == Precision::INT16) {
                    const size_t act_entries = wpack.act_q.size();
                    Qa_in = (offset_index < static_cast<int>(act_entries)) ? wpack.act_q[offset_index] : current_Qa;
                    Qa_out = (offset_index + 1 < static_cast<int>(act_entries)) ? wpack.act_q[offset_index + 1] : Qa_in;
                    Qw = (offset_index < static_cast<int>(wpack.weight_q.size())) ? wpack.weight_q[offset_index] : 0;
                    Qb = (offset_index < static_cast<int>(wpack.bias_q.size())) ? wpack.bias_q[offset_index] : 0;
                    if (pending_route_q >= 0) {
                        Qa_in = pending_route_q;
                    }
                }
                int fused_attention_idx = -1;
                int fused_layer_type = 0;
                int fused_hidden = 0;
                int fused_tile_h = 0;
                int fused_tile_w = 0;
                if (se_pack.present && (i + 1) < net->n &&
                    net->layers[i + 1].type == TSE &&
                    std::getenv("YOLO2_DISABLE_CONV_TSE_FUSE") == nullptr) {
                    const layer &tse = net->layers[i + 1];
                    fused_attention_idx = i + 1;
                    fused_layer_type = 6;
                    fused_hidden = tse.se_hidden;
                    fused_tile_h = (tse.tse_tile_h > 0 && tse.tse_tile_h < output_h) ? tse.tse_tile_h : output_h;
                    fused_tile_w = (tse.tse_tile_w > 0 && tse.tse_tile_w < output_w) ? tse.tse_tile_w : output_w;
                }

                IO_Dtype *call_output = (fused_attention_idx >= 0) ? out_ptr[fused_attention_idx] : out_ptr[i];
                IO_Dtype *call_weight = (fused_attention_idx >= 0) ? Weight_buf : (Weight_buf + woffset);
                IO_Dtype *call_beta = (fused_attention_idx >= 0) ? Beta_buf : (Beta_buf + boffset);
                const int fused_weight_offset = (fused_attention_idx >= 0) ? woffset : 0;
                const int fused_beta_offset = (fused_attention_idx >= 0) ? boffset : 0;
                const int attention_q0 = (fused_attention_idx >= 0)
                    ? static_cast<int>((static_cast<uint32_t>(static_cast<uint16_t>(se_pack.q[1])) << 16) |
                                       static_cast<uint16_t>(se_pack.q[0]))
                    : 0;
                const int attention_q1 = (fused_attention_idx >= 0)
                    ? static_cast<int>((static_cast<uint32_t>(static_cast<uint16_t>(se_pack.q[3])) << 16) |
                                       static_cast<uint16_t>(se_pack.q[2]))
                    : 0;

                YOLO2_FPGA(in_ptr[i], call_output, call_weight, call_beta,
                    l.c,l.n,l.size,
                    l.stride,l.w,l.h,output_w, output_h, l.pad,l.activation==LEAKY?1:0,l.batch_normalize?1:0,
                    TM,TN,TR,TC, (mLoops + 1)*TM, mLoops*TM, (mLoops + 1)*TM, fused_layer_type,
                    Qw, Qa_in, Qa_out, Qb,
                    fused_weight_offset, fused_beta_offset,
                    attention_weight_offset, attention_bias_offset,
                    fused_hidden, attention_q0, attention_q1,
                    fused_tile_h, fused_tile_w);

                woffset += cfg.weight_offsets[offset_index];
                boffset += cfg.beta_offsets[offset_index];
                if (precision == Precision::INT16) {
                    current_Qa = Qa_out;
                    if (i == layout.skip_q_layer_idx) {
                        route24_q = current_Qa; // save skip connection scale before reorg/route
                    }
                    pending_route_q = -1;
                }
#ifndef __SYNTHESIS__
                if (fused_attention_idx >= 0) {
                    const layer &attention = net->layers[fused_attention_idx];
                    dump_layer_stats_line(layer_stats, fused_attention_idx, attention.type,
                                          out_ptr[fused_attention_idx], attention.out_c,
                                          attention.out_h, attention.out_w);
                } else {
                    dump_layer_stats_line(layer_stats, i, l.type, out_ptr[i], l.out_c, l.out_h, l.out_w);
                }
#endif
                offset_index++;
                if (fused_attention_idx >= 0) {
                    i = fused_attention_idx;
                }

                break;
            }
            case MAXPOOL:
                output_w = l.out_h;
                output_h = l.out_w;

                TR = std::min(((OnChipIB_Height-l.size)/l.stride+1),Tr);//keep Kstride>=1
                TC = std::min(((OnChipIB_Width-l.size)/l.stride+1),Tc);
                TR = std::min(output_h,TR);
                TC = std::min(output_w,TC);
                TM = std::min(Tm,Tn);
                TM = std::min(l.c,TM);
                mLoops = (int)ceil(((float)l.c)/TM);

                YOLO2_FPGA(in_ptr[i],out_ptr[i],NULL,NULL,l.c,l.c,
                    l.size,l.stride,l.w,l.h, output_w, output_h, l.pad,0,0,TM,0,TR,TC, (mLoops + 2)*TM, mLoops*TM, (mLoops + 1)*TM, 1,
                    0,0,0,0,
                    0, 0, 0, 0, 0, 0, 0,
                    0, 0);

#ifndef __SYNTHESIS__
                dump_layer_stats_line(layer_stats, i, l.type, out_ptr[i], l.out_c, l.out_h, l.out_w);
#endif
                break;
            case REORG:
                output_w = 26;
                output_h = 32*13;

                TR = std::min(((OnChipIB_Height-l.stride)/l.stride+1),Tr);//keep Kstride>=1
                TR = std::min(output_h,TR);
                TC = std::min(((OnChipIB_Width-l.stride)/l.stride+1),Tc);
                TC = std::min(output_w,TC);
                TM = std::min(Tm,Tn);
                TM = std::min(4,TM);
                mLoops = (int)ceil(((float)4)/TM);

                tmp_ptr_f0 = in_ptr[i];
                for(int k = 0; k<26*64; k++)
                    memcpy((IO_Dtype *)(region_buf.data() + k*26), (IO_Dtype *)(tmp_ptr_f0 + k*32), 26*sizeof(IO_Dtype));
                reorg_cpu(region_buf.data(), output_w, output_h, 4, 2, region_buf2.data());
                tmp_ptr_f0 = region_buf.data();
                memset(region_buf.data(), 0,  13*16*256*sizeof(IO_Dtype));
                for(int k = 0; k<13*256; k++)
                    memcpy((IO_Dtype *)(tmp_ptr_f0 + k*16), (IO_Dtype *)(region_buf2.data() + k*13), 13*sizeof(IO_Dtype));

                if (precision == Precision::INT16 && route24_q > 0) {
                    // Align the reorg branch scale with the skip connection branch before concatenation.
                    const int target_q = std::min(route24_q, current_Qa);
                    const int shift = current_Qa - target_q;
                    if (shift != 0) {
                        const int total = 13 * 16 * 256;
                        for (int idx = 0; idx < total; ++idx) {
                            int32_t v = static_cast<int32_t>(tmp_ptr_f0[idx]);
                            if (shift > 0) {
                                v >>= shift;
                            } else {
                                v <<= -shift;
                            }
                            if (v > 32767) v = 32767;
                            if (v < -32768) v = -32768;
                            tmp_ptr_f0[idx] = static_cast<IO_Dtype>(v);
                        }
                        current_Qa = target_q;
                    }
                    pending_route_q = current_Qa;
                }

                memcpy(out_ptr[i], tmp_ptr_f0, 13*16*256*sizeof(IO_Dtype));

#ifndef __SYNTHESIS__
                dump_layer_stats_line(layer_stats, i, l.type, out_ptr[i], l.out_c, l.out_h, l.out_w);
#endif
                break;
            case ROUTE:
                break;
            case SE:
                throw std::runtime_error("SE layer is not supported in this TSE-only fused build");
            case TSE:
                if (!se_pack.present) {
                    throw std::runtime_error("TSE layer present in cfg but TSE parameter files are missing");
                }
                {
                    const int packed_q0 = static_cast<int>((static_cast<uint32_t>(static_cast<uint16_t>(se_pack.q[1])) << 16) |
                                                           static_cast<uint16_t>(se_pack.q[0]));
                    const int packed_q1 = static_cast<int>((static_cast<uint32_t>(static_cast<uint16_t>(se_pack.q[3])) << 16) |
                                                           static_cast<uint16_t>(se_pack.q[2]));
                    const int tile_h = (l.tse_tile_h > 0 && l.tse_tile_h < l.h) ? l.tse_tile_h : l.h;
                    const int tile_w = (l.tse_tile_w > 0 && l.tse_tile_w < l.w) ? l.tse_tile_w : l.w;
                    YOLO2_FPGA(in_ptr[i], out_ptr[i], se_pack.weights.data(), se_pack.bias.data(),
                               l.c, l.se_hidden, tile_h, tile_w,
                               l.w, l.h, l.w, l.h, 0, 0, 0,
                               1, 1, std::min(l.h, Tr), std::min(l.w, Tc),
                               l.se_hidden, l.se_hidden, l.se_hidden, 4,
                               packed_q0, current_Qa, packed_q1, 0,
                               0, 0, 0, 0, 0, 0, 0,
                               tile_h, tile_w);
                }
#ifndef __SYNTHESIS__
                dump_layer_stats_line(layer_stats, i, l.type, out_ptr[i], l.out_c, l.out_h, l.out_w);
#endif
                break;
            case REGION: {
                tmp_ptr_f0 = in_ptr[i];
                for(int k = 0; k<13*425; k++)
                    for(int j = 0; j < 16; j++)
                    {
                        if(j < 13)
                            region_buf[k*13 + j] = tmp_ptr_f0[k*16 + j];
                    }
                std::vector<float> region_f(region_buf.size());
                if (precision == Precision::INT16 && !wpack.act_q.empty()) {
                    const int q_out = current_Qa;
                    const float scale = std::ldexp(1.0f, -q_out);
                    for (size_t t = 0; t < region_buf.size(); ++t) {
                        region_f[t] = static_cast<float>(region_buf[t]) * scale;
                    }
                } else {
                    for (size_t t = 0; t < region_buf.size(); ++t) {
                        region_f[t] = static_cast<float>(region_buf[t]);
                    }
                }
#ifndef __SYNTHESIS__
                const char *disable_dumps = std::getenv("YOLO2_NO_DUMP");
                const bool do_dump = !(disable_dumps && disable_dumps[0] && disable_dumps[0] != '0');
                const char *dump_raw = std::getenv("YOLO2_DUMP_REGION_RAW_CPU");
                if (!dump_raw || !dump_raw[0]) {
                    dump_raw = std::getenv("YOLO2_DUMP_REGION_RAW");
                }
                if (!dump_raw || !dump_raw[0]) {
                    dump_raw = "yolov2_region_raw_cpu.txt";
                }
                if (do_dump) {
                    dump_float_array_text(dump_raw, region_f.data(), static_cast<size_t>(l.outputs));
                }
#endif
                forward_region_layer(l, region_f.data());
                break;
            }
            default:
                break;
        }
    }

    free(Memory_buf);
}

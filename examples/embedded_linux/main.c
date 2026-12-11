/*
 * Open_KWS Embedded Linux CLI Example (C99 + ONNX Runtime C API)
 * Apache-2.0 License
 *
 * Usage:
 *   ./open_kws_cli <model.onnx> <audio_16k_mono.wav> <pinyin_1> [pinyin_2 ...]
 *
 * Example:
 *   ./open_kws_cli ../../models/open_kws_500k_community.onnx test.wav "hai xiao wen" "ni hao wen wen"
 */
#include "open_kws_c.h"

#include <onnxruntime_c_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK_ORT(api, expr)                                                   \
    do {                                                                       \
        OrtStatus *_st = (expr);                                               \
        if (_st != NULL) {                                                     \
            fprintf(stderr, "ONNX Runtime error: %s\n",                        \
                    (api)->GetErrorMessage(_st));                              \
            (api)->ReleaseStatus(_st);                                         \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* Minimal 16 kHz mono PCM16 WAV reader (skips non-data chunks safely). */
static float *read_wav_16k_mono(const char *path, int *out_samples) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Failed to open WAV: %s\n", path);
        return NULL;
    }
    char hdr[12];
    if (fread(hdr, 1, 12, fp) != 12 || memcmp(hdr, "RIFF", 4) != 0 ||
        memcmp(hdr + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "Not a valid WAV file: %s\n", path);
        fclose(fp);
        return NULL;
    }

    uint16_t channels = 0, bits_per_sample = 0;
    uint32_t sample_rate = 0;
    float *pcm = NULL;
    int n_samples = 0;

    while (!feof(fp)) {
        char id[4];
        uint32_t sz = 0;
        if (fread(id, 1, 4, fp) != 4 || fread(&sz, 4, 1, fp) != 1) break;
        if (memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
            uint8_t fmt[16];
            if (fread(fmt, 1, 16, fp) != 16) break;
            channels = (uint16_t)(fmt[2] | (fmt[3] << 8));
            sample_rate = (uint32_t)(fmt[4] | (fmt[5] << 8) | (fmt[6] << 16) | (fmt[7] << 24));
            bits_per_sample = (uint16_t)(fmt[14] | (fmt[15] << 8));
            if (sz > 16) fseek(fp, (long)(sz - 16), SEEK_CUR);
        } else if (memcmp(id, "data", 4) == 0) {
            if (sample_rate != 16000 || bits_per_sample != 16 || channels < 1) {
                fprintf(stderr, "Expected 16 kHz PCM16 WAV (got %u Hz, %u-bit, %u ch)\n",
                        sample_rate, bits_per_sample, channels);
                fclose(fp);
                return NULL;
            }
            int frames = (int)(sz / (uint32_t)(2 * channels));
            int16_t *raw = (int16_t *)malloc(sz);
            pcm = (float *)malloc((size_t)frames * sizeof(float));
            if (!raw || !pcm || fread(raw, 1, sz, fp) != sz) {
                free(raw);
                free(pcm);
                fclose(fp);
                return NULL;
            }
            for (int i = 0; i < frames; ++i) {
                float acc = 0.0f;
                for (int c = 0; c < channels; ++c) acc += (float)raw[i * channels + c];
                pcm[i] = (acc / (float)channels) / 32768.0f;
            }
            free(raw);
            n_samples = frames;
            break;
        } else {
            fseek(fp, (long)sz, SEEK_CUR);
        }
    }
    fclose(fp);
    *out_samples = n_samples;
    return pcm;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <model.onnx> <audio_16k.wav> <pinyin_1> [pinyin_2 ...]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *wav_path = argv[2];
    const int num_kws = argc - 3;

    /* 1. Compile keywords */
    OpenKwsKeywordState *kws = (OpenKwsKeywordState *)calloc((size_t)num_kws, sizeof(*kws));
    for (int i = 0; i < num_kws; ++i) {
        int toks[OPEN_KWS_MAX_TOKENS];
        int ntok = open_kws_pinyin_to_tokens(argv[3 + i], toks, OPEN_KWS_MAX_TOKENS);
        if (ntok <= 0) {
            fprintf(stderr, "Invalid pinyin keyword: '%s'\n", argv[3 + i]);
            return 1;
        }
        float thr = open_kws_fast_threshold(ntok, "1.0");
        open_kws_kw_init(&kws[i], argv[3 + i], toks, ntok, thr, OPEN_KWS_FPS);
        printf("Keyword[%d]: '%s' (tokens=%d, fast_thr@1.0FA/h=%.3f)\n",
               i, kws[i].name, ntok, thr);
    }

    /* 2. Read WAV & pad 0.3s silence on both head and tail */
    int n_raw = 0;
    float *wav_raw = read_wav_16k_mono(wav_path, &n_raw);
    if (!wav_raw || n_raw <= 0) return 1;
    const int pad = (int)(0.3f * OPEN_KWS_SR); /* 4800 samples each side */
    const int n_total = n_raw + 2 * pad;
    float *wav = (float *)calloc((size_t)n_total, sizeof(float));
    memcpy(wav + pad, wav_raw, (size_t)n_raw * sizeof(float));
    free(wav_raw);

    /* 3. Initialize ONNX Runtime C API (single-thread CPU) */
    const OrtApi *ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env = NULL;
    OrtSessionOptions *opts = NULL;
    OrtSession *session = NULL;
    OrtMemoryInfo *mem_info = NULL;

    CHECK_ORT(ort, ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "open_kws", &env));
    CHECK_ORT(ort, ort->CreateSessionOptions(&opts));
    CHECK_ORT(ort, ort->SetIntraOpNumThreads(opts, 1));
    CHECK_ORT(ort, ort->SetInterOpNumThreads(opts, 1));
    CHECK_ORT(ort, ort->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));
    CHECK_ORT(ort, ort->CreateSession(env, model_path, opts, &session));
    CHECK_ORT(ort, ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info));

    /* 4. Frontend logFbank + ONNX Inference + Streaming CTC Decoder */
    OpenKwsFrontend fe;
    open_kws_frontend_init(&fe);

    double t0 = now_ms();
    int T_in = open_kws_num_frames(n_total);
    float *feats = (float *)malloc((size_t)T_in * OPEN_KWS_NFILT * sizeof(float));
    open_kws_extract_logfbank(&fe, wav, n_total, feats);

    int64_t in_shape[3] = {1, T_in, OPEN_KWS_NFILT};
    OrtValue *in_tensor = NULL;
    CHECK_ORT(ort, ort->CreateTensorWithDataAsOrtValue(
        mem_info, feats, (size_t)T_in * OPEN_KWS_NFILT * sizeof(float),
        in_shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor));

    const char *in_names[1] = {"logfbank"};
    const char *out_names[1] = {"log_probs"};
    OrtValue *out_tensor = NULL;
    CHECK_ORT(ort, ort->Run(session, NULL, in_names, (const OrtValue *const *)&in_tensor, 1,
                            out_names, 1, &out_tensor));

    OrtTensorTypeAndShapeInfo *out_info = NULL;
    CHECK_ORT(ort, ort->GetTensorTypeAndShape(out_tensor, &out_info));
    int64_t out_shape[3] = {0, 0, 0};
    CHECK_ORT(ort, ort->GetDimensions(out_info, out_shape, 3));
    const int T_out = (int)out_shape[1];
    float *log_probs = NULL;
    CHECK_ORT(ort, ort->GetTensorMutableData(out_tensor, (void **)&log_probs));

    OpenKwsHit hits[64];
    int n_hits = open_kws_detect_seq(kws, num_kws, log_probs, T_out, OPEN_KWS_FPS, 1.0f, hits, 64);
    double elapsed_ms = now_ms() - t0;
    double audio_sec = (double)n_raw / (double)OPEN_KWS_SR;

    printf("\nProcessed %.2fs audio in %.2f ms (RTF = %.5f, %.0fx real-time)\n",
           audio_sec, elapsed_ms, (elapsed_ms / 1000.0) / audio_sec,
           audio_sec / (elapsed_ms / 1000.0));
    if (n_hits == 0) {
        printf("No keyword detected.\n");
    } else {
        for (int i = 0; i < n_hits; ++i) {
            printf("  HIT @ %.2fs  '%s'  score=%.3f (thr=%.3f)\n",
                   hits[i].time_sec, hits[i].name, hits[i].score, hits[i].threshold);
        }
    }

    ort->ReleaseTensorTypeAndShapeInfo(out_info);
    ort->ReleaseValue(out_tensor);
    ort->ReleaseValue(in_tensor);
    ort->ReleaseMemoryInfo(mem_info);
    ort->ReleaseSession(session);
    ort->ReleaseSessionOptions(opts);
    ort->ReleaseEnv(env);
    free(feats);
    free(wav);
    free(kws);
    return 0;
}

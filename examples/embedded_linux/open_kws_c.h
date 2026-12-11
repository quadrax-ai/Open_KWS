/*
 * Open_KWS Pure-C99 Frontend, Pinyin Tokenizer & Streaming CTC Decoder
 * Apache-2.0 License
 *
 * Zero external dependencies (libc + libm only).
 * Numerically aligned with open_kws/{frontend.py, pinyin.py, decoder.py}.
 */
#ifndef OPEN_KWS_C_H
#define OPEN_KWS_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPEN_KWS_SR         16000
#define OPEN_KWS_WIN_LEN    400   /* 25 ms @ 16 kHz */
#define OPEN_KWS_WIN_STEP   160   /* 10 ms @ 16 kHz */
#define OPEN_KWS_NFFT       512
#define OPEN_KWS_NBIN       257   /* NFFT / 2 + 1 */
#define OPEN_KWS_NFILT      40
#define OPEN_KWS_VOCAB_SIZE 58
#define OPEN_KWS_FPS        25.0f
#define OPEN_KWS_MAX_TOKENS 32
#define OPEN_KWS_MAX_STATES (2 * OPEN_KWS_MAX_TOKENS + 1)

/* ---- 1. 40-dim logFbank Frontend ---- */
typedef struct {
    float mel_fb[OPEN_KWS_NFILT * OPEN_KWS_NBIN];
    float preemph;
} OpenKwsFrontend;

void open_kws_frontend_init(OpenKwsFrontend *fe);

/* Returns number of frames T for a waveform of length `num_samples`. */
int open_kws_num_frames(int num_samples);

/*
 * Extract (T, 40) row-major float32 logFbank into `out_feats`.
 * `out_feats` must hold at least `open_kws_num_frames(num_samples) * 40` floats.
 * Returns number of frames written (T).
 */
int open_kws_extract_logfbank(
    const OpenKwsFrontend *fe,
    const float *wav,
    int num_samples,
    float *out_feats
);

/* ---- 2. 58-class Toneless Pinyin Tokenizer ---- */
/*
 * Convert space-separated toneless pinyin (e.g. "hai xiao wen" or "da kai kong tiao")
 * into 58-class token IDs (1..57).
 * Returns number of tokens written, or -1 on unknown syllable.
 */
int open_kws_pinyin_to_tokens(const char *pinyin, int *out_tokens, int max_tokens);

/* Quick length-based threshold lookup ("0.2", "1.0", or "3.0" FA/h). */
float open_kws_fast_threshold(int num_tokens, const char *fa_level);

/* ---- 3. History-Independent Streaming CTC `sum` Decoder ---- */
typedef struct {
    char name[64];
    int ext[OPEN_KWS_MAX_STATES];
    uint8_t skip[OPEN_KWS_MAX_STATES];
    float r[OPEN_KWS_MAX_STATES];
    int st[OPEN_KWS_MAX_STATES];
    int L;
    int S;
    int min_f;
    int max_f;
    float threshold;
    int last_fire;
} OpenKwsKeywordState;

typedef struct {
    int kw_index;
    const char *name;
    int frame;
    float time_sec;
    float score;
    float threshold;
} OpenKwsHit;

/* Initialize a single keyword state from token IDs. Returns 0 on success. */
int open_kws_kw_init(
    OpenKwsKeywordState *kw,
    const char *name,
    const int *tokens,
    int num_tokens,
    float threshold,
    float fps
);

/* Reset streaming state for a keyword. */
void open_kws_kw_reset(OpenKwsKeywordState *kw);

/*
 * Advance one frame of (58,) log_probs for a single keyword.
 * Returns the length-normalized CTC `sum` score at frame `t` (or -1e4f if outside duration bounds).
 */
float open_kws_kw_step(
    OpenKwsKeywordState *kw,
    const float *log_probs_58,
    int t
);

/*
 * Run greedy non-overlapping keyword detection over a (T, 58) log_probs sequence.
 * Returns number of hits written into `out_hits` (up to `max_hits`).
 */
int open_kws_detect_seq(
    OpenKwsKeywordState *kws,
    int num_kws,
    const float *log_probs,
    int T,
    float fps,
    float refractory_sec,
    OpenKwsHit *out_hits,
    int max_hits
);

#ifdef __cplusplus
}
#endif

#endif /* OPEN_KWS_C_H */

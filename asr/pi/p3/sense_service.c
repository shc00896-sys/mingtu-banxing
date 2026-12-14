/* Sherpa 1.12.40 C API. Single resident recognizer, one UTF-8 path per input line. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "c-api.h"

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    SherpaOnnxOfflineRecognizerConfig cfg = {0};
    cfg.feat_config.sample_rate = 16000;
    cfg.feat_config.feature_dim = 80;
    cfg.model_config.sense_voice.model = argv[1];
    cfg.model_config.sense_voice.language = "zh";
    cfg.model_config.sense_voice.use_itn = 0;
    cfg.model_config.tokens = argv[2];
    cfg.model_config.provider = "cpu";
    cfg.model_config.num_threads = 2;
    cfg.decoding_method = "greedy_search";
    const SherpaOnnxOfflineRecognizer *r = SherpaOnnxCreateOfflineRecognizer(&cfg);
    if (!r) return 3;
    puts("{\"ready\":true}");
    fflush(stdout);
    char *path = NULL;
    size_t capacity = 0;
    while (getline(&path, &capacity, stdin) >= 0) {
        path[strcspn(path, "\r\n")] = 0;
        const SherpaOnnxWave *w = SherpaOnnxReadWave(path);
        const SherpaOnnxOfflineStream *s = NULL;
        const char *json = NULL;
        if (w && w->sample_rate == 16000) s = SherpaOnnxCreateOfflineStream(r);
        if (s) {
            SherpaOnnxAcceptWaveformOffline(s, w->sample_rate, w->samples, w->num_samples);
            SherpaOnnxDecodeOfflineStream(r, s);
            json = SherpaOnnxGetOfflineStreamResultAsJson(s);
        }
        if (json) {
            for (const char *p = json; *p; ++p) putchar(*p == '\n' || *p == '\r' ? ' ' : *p);
            putchar('\n');
            SherpaOnnxDestroyOfflineStreamResultJson(json);
        } else {
            puts("{\"error\":\"native decode failed\"}");
        }
        if (s) SherpaOnnxDestroyOfflineStream(s);
        if (w) SherpaOnnxFreeWave(w);
        fflush(stdout);
    }
    free(path);
    SherpaOnnxDestroyOfflineRecognizer(r);
    return 0;
}

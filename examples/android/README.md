# Android Deployment (Kotlin + ONNX Runtime Android AAR)

This example runs **Open_KWS Community 500K** fully offline on Android (ARM64 / ARMv7 / x86_64) using the official `onnxruntime-android` AAR and pure Kotlin — zero JNI glue required.

- `OpenKwsCore.kt`: Pure-Kotlin 40-dim logFbank frontend, 58-class toneless pinyin tokenizer, and history-independent streaming CTC `sum` decoder.
- `OpenKwsEngine.kt`: Ready-to-use Android engine that loads `open_kws_500k_community.onnx` from `assets/`.

---

## 1. Add Gradle Dependency (`app/build.gradle.kts`)

```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
```

## 2. Bundle the ONNX Model in `assets/`

Copy `models/open_kws_500k_community.onnx` (1.88 MB) into:

```text
app/src/main/assets/open_kws_500k_community.onnx
```

Copy `OpenKwsCore.kt` and `OpenKwsEngine.kt` into your Kotlin source directory (e.g. `app/src/main/java/cn/quadrax/openkws/`).

## 3. Add Microphone Permission (`AndroidManifest.xml`)

```xml
<uses-permission android:name="android.permission.RECORD_AUDIO" />
```

## 4. Real-Time `AudioRecord` Wake-Word Loop (Kotlin)

```kotlin
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import cn.quadrax.openkws.OpenKwsEngine

val engine = OpenKwsEngine(context, "open_kws_500k_community.onnx", numThreads = 1)
val keywords = engine.compileKeywords(
    pinyinToLabel = mapOf(
        "hai xiao wen" to "嗨小问",
        "ni hao wen wen" to "你好问问",
        "da kai kong tiao" to "打开空调",
    ),
    faLevel = "1.0", // "0.2" (strict) | "1.0" (balanced) | "3.0" (sensitive)
)

val sr = 16000
val windowSamples = sr * 2          // 2.0 s rolling window
val hopSamples = sr / 5             // 0.2 s stride
val ring = ShortArray(windowSamples)
val chunk = ShortArray(hopSamples)

val minBuf = AudioRecord.getMinBufferSize(
    sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
)
val recorder = AudioRecord(
    MediaRecorder.AudioSource.VOICE_RECOGNITION,
    sr,
    AudioFormat.CHANNEL_IN_MONO,
    AudioFormat.ENCODING_PCM_16BIT,
    maxOf(minBuf, hopSamples * 4),
)

recorder.startRecording()
while (isRunning) {
    val n = recorder.read(chunk, 0, hopSamples)
    if (n <= 0) continue
    System.arraycopy(ring, n, ring, 0, windowSamples - n)
    System.arraycopy(chunk, 0, ring, windowSamples - n, n)

    val hits = engine.detectPcm16(ring, keywords)
    for (hit in hits) {
        // Trigger wake-up callback on UI / voice assistant thread
        onWakeWordDetected(hit.name, hit.score)
    }
}
recorder.stop()
recorder.release()
engine.close()
```

## 5. Optional: C / JNI Integration via Android NDK

If your Android app already uses C++ / NDK (`CMakeLists.txt`), you can directly reuse the zero-dependency C99 files from `../embedded_linux/open_kws_c.{h,c}` alongside `onnxruntime-android`'s C/C++ headers (via Gradle Prefab `buildFeatures { prefab = true }`).

> **Need ultra-low-power commercial far-field SDKs (Android / iOS / Linux / MCU)?**
> Try **QuadraX DeepVoice v3** live at [https://www.quadrax.cn/kws.html](https://www.quadrax.cn/kws.html).

import { SAMPLE_RATE } from "./audio-math";
import { blobToPcm } from "./extract-audio";

/**
 * Compresses speech audio to Opus in a WebM file (≈ 10× smaller than WAV) so it can be
 * embedded in the interactive transcript and the minutes. Falls back to the original audio
 * when the browser can't encode Opus.
 */
export async function compressSpeech(blob: Blob, name = "audio.wav"): Promise<Blob> {
  try {
    const { AudioSample, AudioSampleSource, BufferTarget, Output, WebMOutputFormat, canEncodeAudio } = await import(
      "mediabunny"
    );
    const bitrate = 32000;
    // Opus works natively at 48 kHz; resample if the encoder doesn't take 16 kHz directly.
    const direct = await canEncodeAudio("opus", { numberOfChannels: 1, sampleRate: SAMPLE_RATE, bitrate });
    const resampled = !direct && (await canEncodeAudio("opus", { numberOfChannels: 1, sampleRate: 48000, bitrate }));
    if (!direct && !resampled) return blob;

    const pcm = await blobToPcm(blob, name);
    const output = new Output({ format: new WebMOutputFormat(), target: new BufferTarget() });
    const source = new AudioSampleSource({
      codec: "opus",
      bitrate,
      ...(resampled ? { transform: { sampleRate: 48000 } } : {}),
    });
    output.addAudioTrack(source);
    await output.start();

    const chunk = SAMPLE_RATE * 5;
    for (let i = 0; i < pcm.length; i += chunk) {
      const sample = new AudioSample({
        data: pcm.slice(i, Math.min(pcm.length, i + chunk)),
        format: "f32-planar",
        numberOfChannels: 1,
        sampleRate: SAMPLE_RATE,
        timestamp: i / SAMPLE_RATE,
      });
      await source.add(sample);
      sample.close();
    }
    await output.finalize();
    const buffer = output.target.buffer;
    if (!buffer) return blob;
    const compressed = new Blob([buffer], { type: "audio/webm" });
    return compressed.size < blob.size ? compressed : blob;
  } catch {
    return blob;
  }
}

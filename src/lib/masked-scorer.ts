/**
 * Measures how well a word fits its sentence with a "fill in the blank" language model:
 * the word is hidden, piece by piece, and the model says how likely each piece is in that
 * place (pseudo-log-likelihood). Comparing candidates tells which word makes sense there.
 */
import { AutoModelForMaskedLM, AutoTokenizer, Tensor } from "@huggingface/transformers";

/* eslint-disable @typescript-eslint/no-explicit-any */

/** Tokens of context kept on each side of the word (enough to judge, small enough to be fast). */
const LEFT_TOKENS = 20;
const RIGHT_TOKENS = 12;

export class MaskedScorer {
  private constructor(
    private readonly tokenizer: any,
    private readonly model: any,
  ) {}

  static async load(
    id: string,
    options: { device?: "webgpu" | "wasm"; dtype?: string; progress_callback?: (info: any) => void } = {},
  ): Promise<MaskedScorer> {
    const [tokenizer, model] = await Promise.all([
      AutoTokenizer.from_pretrained(id, { progress_callback: options.progress_callback }),
      AutoModelForMaskedLM.from_pretrained(id, {
        device: options.device ?? "wasm",
        dtype: (options.dtype ?? "q8") as any,
        progress_callback: options.progress_callback,
      }),
    ]);
    return new MaskedScorer(tokenizer, model);
  }

  private encode(text: string): number[] {
    return text.trim() ? (this.tokenizer.encode(text.trim(), { add_special_tokens: false }) as number[]) : [];
  }

  /**
   * Score of each candidate placed between `left` and `right` (higher = fits better).
   * The score is the sum of the log-probabilities of the word's pieces.
   */
  async score(left: string, candidates: string[], right: string): Promise<number[]> {
    const tok = this.tokenizer;
    // Start/end codes as the model adds them to any sentence ([CLS]…[SEP] or <s>…</s>).
    const specials = tok.encode("", { add_special_tokens: true }) as number[];
    const cls = specials[0];
    const sep = specials.at(-1);
    const mask = tok.mask_token_id ?? tok.convert_tokens_to_ids?.(tok.mask_token);
    if (cls == null || sep == null || mask == null || specials.length < 2) throw new Error("Modelo sem token de máscara.");
    const leftIds = this.encode(left).slice(-LEFT_TOKENS);
    const rightIds = this.encode(right).slice(0, RIGHT_TOKENS);
    const needsTypes = this.model.config?.model_type === "bert";

    const scores: number[] = [];
    for (const word of candidates) {
      const wordIds = this.encode(word);
      if (wordIds.length === 0) {
        scores.push(-Infinity);
        continue;
      }
      const ids = [cls, ...leftIds, ...wordIds, ...rightIds, sep];
      const first = 1 + leftIds.length;
      const rows = wordIds.length;
      const n = ids.length;
      const input = new BigInt64Array(rows * n);
      for (let r = 0; r < rows; r++) {
        for (let j = 0; j < n; j++) input[r * n + j] = BigInt(j === first + r ? mask : ids[j]!);
      }
      const feeds: Record<string, Tensor> = {
        input_ids: new Tensor("int64", input, [rows, n]),
        attention_mask: new Tensor("int64", new BigInt64Array(rows * n).fill(1n), [rows, n]),
      };
      if (needsTypes) feeds.token_type_ids = new Tensor("int64", new BigInt64Array(rows * n), [rows, n]);
      const { logits } = await this.model(feeds);
      const data = logits.data as Float32Array;
      const vocab = logits.dims[2] as number;
      let total = 0;
      for (let r = 0; r < rows; r++) {
        const offset = (r * n + first + r) * vocab;
        let max = -Infinity;
        for (let v = 0; v < vocab; v++) if (data[offset + v]! > max) max = data[offset + v]!;
        let sum = 0;
        for (let v = 0; v < vocab; v++) sum += Math.exp(data[offset + v]! - max);
        total += data[offset + wordIds[r]!]! - max - Math.log(sum);
      }
      logits.dispose?.();
      scores.push(total);
    }
    return scores;
  }

  async dispose() {
    await this.model.dispose?.();
  }
}

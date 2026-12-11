// FAQ matching that runs entirely in the browser (and in Node for the evaluation).
// The same model as the Python version, all-MiniLM-L6-v2, runs through Transformers.js.

export const MODEL_ID = "Xenova/all-MiniLM-L6-v2";
// Quantized 8-bit weights (~23 MB). The Node evaluation uses the same setting,
// so the reported accuracy is the accuracy of what visitors actually run.
export const MODEL_DTYPE = "q8";
// Minimum cosine similarity for an answer; below it the bot falls back.
// Checked with eval/evaluate_browser.mjs (see README, Evaluation).
export const THRESHOLD = 0.3;
export const FALLBACK = "Sorry, I couldn't find an answer to that question.";

const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

/**
 * Build a bot from a Transformers.js feature-extraction pipeline and the FAQ list.
 * Embeddings are mean-pooled and normalized, as in sentence-transformers,
 * so cosine similarity is a plain dot product.
 */
export async function createBot(extractor, faqs, threshold = THRESHOLD) {
  const embed = async (texts) =>
    (await extractor(texts, { pooling: "mean", normalize: true })).tolist();

  const faqEmbeddings = await embed(faqs.map((f) => f.q));

  async function scoreMany(questions) {
    const qEmb = await embed(questions);
    return qEmb.map((e) => {
      let best = 0, bestScore = -Infinity;
      faqEmbeddings.forEach((f, i) => {
        const s = dot(e, f);
        if (s > bestScore) { bestScore = s; best = i; }
      });
      return { index: best, score: bestScore, embedding: e };
    });
  }

  async function ask(question) {
    const [{ index, score, embedding }] = await scoreMany([question]);
    return {
      answer: score >= threshold ? faqs[index].a : FALLBACK,
      matched_question: faqs[index].q,
      score,
      user_embedding: embedding,
      matched_embedding: faqEmbeddings[index],
    };
  }

  return { ask, scoreMany };
}

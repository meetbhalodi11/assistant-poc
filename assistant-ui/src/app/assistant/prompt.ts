import type { ChatMessageIn } from './engines';
import type { SearchHit } from './retrieval';

export const NOT_FOUND = "I couldn't find that in the documentation.";

export const SYSTEM_PROMPT = [
  "You are the help assistant inside a Christie cinema projector's web interface.",
  "Answer the user's question using only the documentation excerpts they provide.",
  'Rules:',
  '- Use only facts from the excerpts. Never guess values, menu names or steps.',
  '- If the question asks how to do something and an excerpt lists steps for it, give all of those steps in order as a numbered list, with menu and button names exactly as written.',
  '- Otherwise answer in one to three sentences.',
  '- After the answer, cite the excerpt numbers you used, like [1].',
  `- If the excerpts do not answer the question, reply exactly: "${NOT_FOUND}"`,
].join('\n');

export interface PastTurn {
  question: string;
  answer: string;
}

export function buildMessages(
  question: string,
  hits: SearchHit[],
  history: PastTurn[],
  maxExcerptChars: number,
): ChatMessageIn[] {
  const messages: ChatMessageIn[] = [{ role: 'system', content: SYSTEM_PROMPT }];
  for (const turn of history) {
    messages.push({ role: 'user', content: turn.question });
    messages.push({ role: 'assistant', content: turn.answer });
  }
  const excerpts = hits
    // Page numbers stay out of the excerpt header: the model tended to copy them
    // into the answer. The UI shows them under the answer instead.
    .map(({ chunk }, i) => `[${i + 1}] Section: ${chunk.section}\n${chunk.text.slice(0, maxExcerptChars)}`)
    .join('\n\n');
  messages.push({
    role: 'user',
    content: `Documentation excerpts:\n${excerpts}\n\nQuestion: ${question}`,
  });
  return messages;
}

/** Excerpt numbers the answer cites, e.g. "[1]" or "[1, 3]". */
export function citedNumbers(answer: string, count: number): number[] {
  const found = new Set<number>();
  for (const m of answer.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)) {
    for (const n of m[1].split(',')) {
      const k = Number(n.trim());
      if (k >= 1 && k <= count) found.add(k);
    }
  }
  return [...found].sort((a, b) => a - b);
}

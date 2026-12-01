// Single-request <USER_REQUEST> history text budget for ACP rebuilds.
//
// agy_acp_server renders all prompt blocks into a single <USER_REQUEST> and
// silently truncates from the tail past ~192 KiB (live-probed 2026-12-01).
// When an ACP rebuild's serialized history would exceed the safe 180 KiB
// budget, this module writes the full lossless JSONL history to a local
// content-addressed snapshot file and packs the context block deterministically:
//   1. Preserve compression summary anchors (ACP `compress` calls/results and
//      native compaction summaries) up to the summary reserve.
//   2. Pack the contiguous newest conversation tail with all remaining budget,
//      compacting oversized individual entries so one giant tool output/call
//      cannot evict several recent turns.

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import {
	HISTORY_FRAMING_LINES,
	serializeHistoryEntry,
	type HistoryContent,
	type HistoryEntry,
} from "../history-projection.js";

export const USER_REQUEST_TEXT_BUDGET_BYTES = 180 * 1024;
const RESOURCE_WRAPPER_OVERHEAD_BYTES = 1024;
const MAX_OVERFLOW_ENTRY_BYTES = 16 * 1024;
const COMPACT_TEXT_EDGE_CHARS = 2000;
const COMPACT_TOOL_ARG_PREVIEW_CHARS = 1500;
const MIN_TAIL_BUDGET_FRACTION = 0.4;
const MAX_RESERVED_TAIL_BYTES = 60 * 1024;

export interface TrimmedHistorySummary {
	originalBytes: number;
	trimmedBytes: number;
	budgetBytes: number;
	keptSummaries: number;
	keptTail: number;
	omittedEntries: number;
	compactedEntries: number;
	snapshotPath?: string;
}

export interface HistoryBudgetResult {
	text?: string;
	keptEntryIds: Set<string>;
	trimmed?: TrimmedHistorySummary;
}

function byteLen(text: string): number {
	return Buffer.byteLength(text, "utf8");
}

function writeOverflowSnapshot(overflowDir: string, fullText: string): string | undefined {
	try {
		fs.mkdirSync(overflowDir, { recursive: true, mode: 0o700 });
		const digest = createHash("sha256").update(fullText, "utf8").digest("hex").slice(0, 16);
		const filePath = path.join(overflowDir, `history-${digest}.jsonl`);
		try {
			fs.writeFileSync(filePath, fullText, { encoding: "utf8", mode: 0o600, flag: "wx" });
		} catch (err) {
			if (!(err instanceof Error) || !("code" in err) || (err as NodeJS.ErrnoException).code !== "EEXIST") {
				throw err;
			}
		}
		return filePath;
	} catch {
		return undefined;
	}
}

function findSummaryAnchorIndices(entries: readonly HistoryEntry[]): Set<number> {
	const failedCompressCallIds = new Set<string>();
	for (const entry of entries) {
		if (entry.role === "toolResult" && entry.toolName === "compress" && entry.isError && entry.toolCallId) {
			failedCompressCallIds.add(entry.toolCallId);
		}
	}
	const anchors = new Set<number>();
	for (let i = 0; i < entries.length; i++) {
		const entry = entries[i]!;
		const validCompressCall =
			entry.role === "assistant" &&
			entry.content.some((block) => {
				if (block.type !== "toolCall" || block.name !== "compress") return false;
				if (failedCompressCallIds.has(block.id)) return false;
				const args = block.arguments as { content?: unknown } | undefined;
				return Array.isArray(args?.content) && args.content.length > 0;
			});
		const validCompressResult = entry.role === "toolResult" && entry.toolName === "compress" && !entry.isError;
		const summaryUser =
			entry.role === "user" &&
			entry.content.some(
				(block) =>
					block.type === "text" &&
					(block.text.includes("compacted into the following summary") ||
						block.text.startsWith("[Compressed conversation section]")),
			);
		if (validCompressCall || validCompressResult || summaryUser) anchors.add(i);
	}
	return anchors;
}

function truncateText(text: string, maxEdgeChars: number, entryId: string, snapshotPath?: string): string {
	const ref = snapshotPath ? ` in ${snapshotPath}` : "";
	if (text.length <= maxEdgeChars * 2 + 256) return text;
	const omittedBytes = byteLen(text.slice(maxEdgeChars, text.length - maxEdgeChars));
	return (
		text.slice(0, maxEdgeChars) +
		`\n... [truncated ${omittedBytes} bytes in rebuilt history; full entry ${entryId}${ref}] ...\n` +
		text.slice(text.length - maxEdgeChars)
	);
}

function compactOversizedEntry(
	entry: HistoryEntry,
	maxBytes: number,
	snapshotPath?: string,
): { entry: HistoryEntry; serialized: string; compacted: boolean } {
	const raw = serializeHistoryEntry(entry);
	if (byteLen(raw) <= maxBytes) return { entry, serialized: raw, compacted: false };

	const edgeChars = Math.max(200, Math.min(COMPACT_TEXT_EDGE_CHARS, Math.floor(maxBytes / 8)));
	const argPreviewChars = Math.max(200, Math.min(COMPACT_TOOL_ARG_PREVIEW_CHARS, Math.floor(maxBytes / 6)));
	const content: HistoryContent[] = entry.content.map((block) => {
		if (block.type === "text") {
			return { type: "text", text: truncateText(block.text, edgeChars, entry.id, snapshotPath) };
		}
		if (block.type === "toolCall") {
			const serializedArgs = JSON.stringify(block.arguments ?? null);
			if (byteLen(serializedArgs) > Math.max(1024, argPreviewChars * 2)) {
				return {
					type: "toolCall",
					id: block.id,
					name: block.name,
					arguments: {
						_truncated: true,
						originalBytes: byteLen(serializedArgs),
						preview: serializedArgs.slice(0, argPreviewChars),
						entryId: entry.id,
						...(snapshotPath ? { snapshotPath } : {}),
					},
				};
			}
		}
		return block;
	});
	let candidate: HistoryEntry = { ...entry, content };
	let serialized = serializeHistoryEntry(candidate);
	if (byteLen(serialized) > maxBytes) {
		const ref = snapshotPath ? ` in ${snapshotPath}` : "";
		candidate = {
			...entry,
			content: [
				{
					type: "text",
					text: `[oversized entry ${entry.id} (${byteLen(raw)} bytes) omitted from rebuilt history; inspect full entry${ref}]`,
				},
			],
		};
		serialized = serializeHistoryEntry(candidate);
	}
	return { entry: candidate, serialized, compacted: true };
}

function formatBanner(
	userBudgetBytes: number,
	originalBytes: number,
	trimmedBytes: number,
	keptSummaries: number,
	keptTail: number,
	omittedEntries: number,
	compactedEntries: number,
	snapshotPath?: string,
): string {
	const toKiB = (bytes: number) => `${Math.max(1, Math.round(bytes / 1024))} KiB`;
	const lines = [
		`Note: Rebuilt history exceeded the ${toKiB(userBudgetBytes)} single-request text budget (${toKiB(originalBytes)} -> ${toKiB(trimmedBytes)}).`,
		`Kept ${keptSummaries} summary anchor(s) and ${keptTail} newest entries; omitted ${omittedEntries} earlier uncompressed entries${compactedEntries > 0 ? ` and compacted ${compactedEntries} oversized entry/entries` : ""}.`,
	];
	if (snapshotPath) {
		lines.push(`Full lossless history snapshot saved to: ${snapshotPath} (use \`read\` if you need omitted details).`);
	}
	return lines.join("\n");
}

/** Fit serialized rebuild history into agy_acp_server's single-request
 *  <USER_REQUEST> text budget without silent tail truncation. */
export function fitHistoryToUserRequestBudget(
	entries: readonly HistoryEntry[],
	fullEmbeddedContext: string,
	promptBytes: number,
	options: { overflowDir?: string; userRequestTextBudgetBytes?: number } = {},
): HistoryBudgetResult {
	const userBudget = options.userRequestTextBudgetBytes ?? USER_REQUEST_TEXT_BUDGET_BYTES;
	const historyBudget = Math.max(0, userBudget - promptBytes - RESOURCE_WRAPPER_OVERHEAD_BYTES);
	const originalBytes = byteLen(fullEmbeddedContext);
	if (originalBytes <= historyBudget) {
		return {
			text: fullEmbeddedContext,
			keptEntryIds: new Set(entries.map((entry) => entry.id)),
		};
	}

	const snapshotPath = options.overflowDir ? writeOverflowSnapshot(options.overflowDir, fullEmbeddedContext) : undefined;
	const framing = HISTORY_FRAMING_LINES.join("\n");
	const worstBanner = formatBanner(userBudget, originalBytes, historyBudget, entries.length, entries.length, entries.length, entries.length, snapshotPath);
	const headerOverhead = byteLen(framing) + 1 + byteLen(worstBanner) + 64;
	const availableForLines = historyBudget - headerOverhead;

	if (availableForLines <= 0) {
		const pointer = snapshotPath
			? `Note: Rebuilt history (${Math.round(originalBytes / 1024)} KiB) exceeded the single-request text budget; full lossless snapshot saved to: ${snapshotPath} (use \`read\` if needed).`
			: `Note: Rebuilt history (${Math.round(originalBytes / 1024)} KiB) exceeded the single-request text budget and was omitted.`;
		const text = byteLen(pointer) <= historyBudget ? pointer : undefined;
		return {
			...(text ? { text } : {}),
			keptEntryIds: new Set<string>(),
			trimmed: {
				originalBytes,
				trimmedBytes: text ? byteLen(text) : 0,
				budgetBytes: historyBudget,
				keptSummaries: 0,
				keptTail: 0,
				omittedEntries: entries.length,
				compactedEntries: 0,
				...(snapshotPath ? { snapshotPath } : {}),
			},
		};
	}

	const summaryIndices = findSummaryAnchorIndices(entries);
	const minTailReserve = Math.min(Math.floor(availableForLines * MIN_TAIL_BUDGET_FRACTION), MAX_RESERVED_TAIL_BYTES);
	const summaryCap = Math.max(0, availableForLines - minTailReserve);

	const kept = new Map<number, { line: string; isSummary: boolean; compacted: boolean }>();
	let summaryBytes = 0;
	for (let i = entries.length - 1; i >= 0; i--) {
		if (!summaryIndices.has(i)) continue;
		const entry = entries[i]!;
		const raw = serializeHistoryEntry(entry);
		let line = raw;
		let compacted = false;
		if (byteLen(raw) > summaryCap && summaryCap >= 1024) {
			const shrunk = compactOversizedEntry(entry, Math.min(MAX_OVERFLOW_ENTRY_BYTES, summaryCap - 1), snapshotPath);
			line = shrunk.serialized;
			compacted = shrunk.compacted;
		}
		const cost = byteLen(line) + 1;
		if (summaryBytes + cost <= summaryCap) {
			kept.set(i, { line, isSummary: true, compacted });
			summaryBytes += cost;
		}
	}

	let remainingTail = availableForLines - summaryBytes;
	let keptTailCount = 0;
	for (let i = entries.length - 1; i >= 0; i--) {
		if (kept.has(i)) continue;
		const entry = entries[i]!;
		const cap =
			keptTailCount === 0 && remainingTail >= 600
				? Math.min(MAX_OVERFLOW_ENTRY_BYTES, remainingTail - 16)
				: MAX_OVERFLOW_ENTRY_BYTES;
		const { serialized, compacted } = compactOversizedEntry(entry, cap, snapshotPath);
		const cost = byteLen(serialized) + 1;
		if (cost <= remainingTail) {
			kept.set(i, { line: serialized, isSummary: false, compacted });
			remainingTail -= cost;
			keptTailCount += 1;
		} else {
			break;
		}
	}

	const assemble = () => {
		const ordered = [...kept.entries()].sort(([a], [b]) => a - b);
		let keptSummaries = 0;
		let keptTail = 0;
		let compactedEntries = 0;
		for (const [, item] of ordered) {
			if (item.isSummary) keptSummaries += 1;
			else keptTail += 1;
			if (item.compacted) compactedEntries += 1;
		}
		const omittedEntries = entries.length - ordered.length;
		const body = ordered.map(([, item]) => item.line).join("\n");
		const preliminaryBanner = formatBanner(
			userBudget,
			originalBytes,
			byteLen(framing) + byteLen(body) + byteLen(worstBanner),
			keptSummaries,
			keptTail,
			omittedEntries,
			compactedEntries,
			snapshotPath,
		);
		const approxText = [framing, preliminaryBanner, ...(body ? [body] : [])].join("\n");
		const finalBanner = formatBanner(
			userBudget,
			originalBytes,
			byteLen(approxText),
			keptSummaries,
			keptTail,
			omittedEntries,
			compactedEntries,
			snapshotPath,
		);
		const text = [framing, finalBanner, ...(body ? [body] : [])].join("\n");
		return { text, ordered, keptSummaries, keptTail, omittedEntries, compactedEntries };
	};

	let result = assemble();
	while (byteLen(result.text) > historyBudget && kept.size > 0) {
		const orderedKeys = [...kept.keys()].sort((a, b) => a - b);
		const dropKey = orderedKeys.find((idx) => !kept.get(idx)?.isSummary) ?? orderedKeys[0]!;
		kept.delete(dropKey);
		result = assemble();
	}

	const keptEntryIds = new Set<string>(result.ordered.map(([idx]) => entries[idx]!.id));
	return {
		text: result.text,
		keptEntryIds,
		trimmed: {
			originalBytes,
			trimmedBytes: byteLen(result.text),
			budgetBytes: historyBudget,
			keptSummaries: result.keptSummaries,
			keptTail: result.keptTail,
			omittedEntries: result.omittedEntries,
			compactedEntries: result.compactedEntries,
			...(snapshotPath ? { snapshotPath } : {}),
		},
	};
}

// Per-turn orchestrator for history-sync handoff turns (handoff = "sync").
//
// Wraps the pure plan/coordinator modules around one provider turn: prepare
// the plan from the pi transcript plus the session record, assemble the
// driver input (framed history resource block + deduped images), and settle
// the turn with the documented outcome ordering. Store writes stay with the
// provider (rotation guards live there); record() only builds the zeroed
// persist contract shape.
// Run: npm test

import { projectHistory, type HistoryProjection } from "../history-projection.js";
import { SessionSyncCoordinator, type HistorySyncPlan, type SessionSyncState, type SyncOptions } from "../history-sync.js";
import type { AgySession } from "../sessions.js";
import type { Message } from "@earendil-works/pi-ai";
import {
	fitHistoryToUserRequestBudget,
	USER_REQUEST_TEXT_BUDGET_BYTES,
	type TrimmedHistorySummary,
} from "./history-budget.js";

export { USER_REQUEST_TEXT_BUDGET_BYTES, type TrimmedHistorySummary };

/** Thrown by inputFor when the framed turn would exceed the outbound budget;
 *  the provider uses it to report a budget refusal without string matching. */
export class OutboundFrameBudgetError extends Error {}

export interface AcpHistorySyncOptions extends SyncOptions {
	/** Directory where full lossless rebuilt history snapshots are written when
	 *  rebuilt history exceeds agy_acp_server's ~180 KiB single-request text
	 *  budget. Omitted in pure/in-memory unit tests. */
	overflowDir?: string;
	/** Override for the single-request <USER_REQUEST> text budget (bytes). */
	userRequestTextBudgetBytes?: number;
}

export interface SyncTurnOutcome {
	ok: boolean;
	conversationId?: string | null;
	/** The driver invoked the transport prompt call (weaker than delivery). */
	promptAttempted?: boolean;
	/** The transport reported a terminal result for the prompt. */
	promptTerminal?: boolean;
	aborted?: boolean;
}

export interface SyncInput {
	prompt: string;
	images?: Array<{ data: string; mimeType: string }>;
	contextBlock?: { uri: string; text: string };
	/** Number of oldest historical image attachments omitted to fit the
	 *  outbound frame budget (set only when trimming occurred). */
	trimmedHistoryImages?: number;
	/** Details when rebuilt history text was trimmed to fit agy_acp_server's
	 *  single-request <USER_REQUEST> text ceiling (~180 KiB). */
	trimmedHistory?: TrimmedHistorySummary;
}

export type SyncFinishResult = { settled: "terminal" } | { settled: "invalidated"; reason: string };

const HISTORY_URI = "urn:pi-bridge:history:v1";
const FRAME_MARGIN_BYTES = 2048;
// The engine ACCEPTS outbound frames past ~3.8MiB but silently truncates
// the resource there (probe-acp-frame 2026-11-24: "truncated at 4002908
// bytes" on a 4MiB block), so the lossless budget sits safely below the
// truncation point - well under frame-guard's 32MiB inbound cap.
const OUTBOUND_FRAME_BUDGET_BYTES = 3 * 1024 * 1024;

export class AcpHistorySync {
	#coordinator: SessionSyncCoordinator;
	#messages: Message[];
	#conversationId: string | null;
	#options: AcpHistorySyncOptions;
	#plan: HistorySyncPlan;

	constructor(messages: readonly Message[], existing?: AgySession | null, options: AcpHistorySyncOptions = {}) {
		this.#messages = [...messages];
		this.#options = options;
		this.#coordinator = new SessionSyncCoordinator(existing?.sync);
		this.#plan = this.#coordinator.prepare(this.#projection(), options);
		// A rebuild deliberately starts a fresh conversation: the tracked id
		// must be null so the outcome id is adopted instead of classified as a
		// binding change, and a mid-turn crash cannot resurrect the stale id.
		this.#conversationId = this.#plan.kind === "rebuild" ? null : (existing?.conversationId ?? null);
	}

	#projection(): HistoryProjection {
		return projectHistory(this.#messages);
	}

	get plan(): HistorySyncPlan {
		return this.#plan;
	}

	/** A rebuild always starts a fresh conversation, even over an old binding. */
	get freshConversation(): boolean {
		return this.#plan.kind === "rebuild";
	}

	/** Null while an unbound rebuild is pending; warm sessions keep theirs. */
	get boundConversationId(): string | null {
		return this.#plan.kind === "rebuild" ? null : this.#conversationId;
	}

	get snapshot(): SessionSyncState {
		return this.#coordinator.snapshot;
	}

	/** Re-plan from idle (multi-turn reuse); the constructor already planned. */
	prepare(): HistorySyncPlan {
		this.#plan = this.#coordinator.prepare(this.#projection(), this.#options);
		return this.#plan;
	}

	bound(turnId: string): void {
		this.#coordinator.bound(turnId);
	}

	/** Write-ahead adoption from the driver's onSessionBound hook: the fresh
	 *  conversation id is known before the prompt, so a mid-turn crash still
	 *  persists the right binding. No-op once tracked. */
	adoptBinding(sessionId: string): void {
		if (!this.#conversationId) this.#conversationId = sessionId;
	}

	/** Session/load failed: invalidate, re-plan as a rebuild over the same
	 *  transcript, unbind, and return the complete fresh-conversation input
	 *  (system-prompt-bearing prompt plus full history block and images).
	 *  The recreated conversation is adopted by the next finish, not treated
	 *  as a binding change. */
	loadFailed(request: { prompt: string; images?: Array<{ data: string; mimeType: string }> }): SyncInput {
		this.#coordinator.invalidate("session-load-failed");
		this.#conversationId = null;
		this.#plan = this.#coordinator.prepare(this.#projection(), { ...this.#options, continuation: false });
		return this.inputFor(request);
	}

	dispatching(): void {
		this.#coordinator.dispatching();
	}

	park(messages: readonly Message[], assistant: Message): void {
		this.#coordinator.park(projectHistory(messages), assistant);
	}

	terminal(messages: readonly Message[], assistant: Message, conversationId?: string | null): void {
		this.#coordinator.terminal(projectHistory(messages), assistant);
		if (conversationId) this.#conversationId = conversationId;
	}

	invalidate(reason: string): void {
		this.#coordinator.invalidate(reason);
	}

	/** Churn-gate latch: the session goes back to the digest flow after this
	 *  turn's record persists. */
	markDigestFallback(): void {
		this.#coordinator.markDigestFallback();
	}

	/** Assemble the driver turn input: prompt, request + deduped history
	 *  images, and the framed history resource block when history is owed.
	 *  When historical image attachments push the frame past the outbound
	 *  budget, omits the oldest historical images first (keeping their JSONL
	 *  sha256 placeholders intact) while never touching current-request images
	 *  or truncating text history. Hard-fails if the frame still exceeds the
	 *  budget after all historical images are omitted. */
	inputFor(request: { prompt: string; images?: Array<{ data: string; mimeType: string }> }): SyncInput {
		const promptBytes = Buffer.byteLength(request.prompt, "utf8");
		const historyFit =
			this.#plan.history.length > 0 && this.#plan.embeddedContext
				? fitHistoryToUserRequestBudget(this.#plan.history, this.#plan.embeddedContext, promptBytes, {
						overflowDir: this.#options.overflowDir,
						userRequestTextBudgetBytes: this.#options.userRequestTextBudgetBytes,
					})
				: undefined;
		const keptEntryIds = historyFit?.keptEntryIds;

		const requestImages = [...(request.images ?? [])];
		const seen = new Set(requestImages.map((image) => image.mimeType + ":" + image.data));
		const historyImages: Array<{ data: string; mimeType: string; sha256: string }> = [];
		for (const image of this.#plan.historyImages) {
			if (keptEntryIds && !keptEntryIds.has(image.entryId)) continue;
			const key = image.mimeType + ":" + image.data;
			if (seen.has(key)) continue;
			seen.add(key);
			historyImages.push({ data: image.data, mimeType: image.mimeType, sha256: image.sha256 });
		}
		const buildInput = (keptHistoryCount: number): SyncInput => {
			const droppedCount = historyImages.length - keptHistoryCount;
			const keptHistory = droppedCount > 0 ? historyImages.slice(droppedCount) : historyImages;
			const images = [
				...requestImages,
				...keptHistory.map(({ data, mimeType }) => ({ data, mimeType })),
			];
			const input: SyncInput = { prompt: request.prompt, ...(images.length ? { images } : {}) };
			if (historyFit?.text) {
				let text = historyFit.text;
				if (droppedCount > 0) {
					const omitted = historyImages
						.slice(0, droppedCount)
						.map((img) => img.sha256.slice(0, 12))
						.join(", ");
					const note = `Note: ${droppedCount} oldest historical image attachment(s) (sha256: ${omitted}) were omitted to stay within the 3 MiB outbound frame budget; their placeholders remain in the JSONL below and can be re-read from disk if needed.`;
					text = `${note}\n${text}`;
				}
				input.contextBlock = { uri: HISTORY_URI, text };
			}
			if (droppedCount > 0) input.trimmedHistoryImages = droppedCount;
			if (historyFit?.trimmed) input.trimmedHistory = historyFit.trimmed;
			return input;
		};
		const frameBytes = (candidate: SyncInput): number => {
			const wire = {
				prompt: candidate.prompt,
				...(candidate.images ? { images: candidate.images } : {}),
				...(candidate.contextBlock ? { contextBlock: candidate.contextBlock } : {}),
			};
			return Buffer.byteLength(JSON.stringify(wire)) + FRAME_MARGIN_BYTES;
		};

		let keptHistoryCount = historyImages.length;
		let input = buildInput(keptHistoryCount);
		let bytes = frameBytes(input);
		while (bytes > OUTBOUND_FRAME_BUDGET_BYTES && keptHistoryCount > 0) {
			keptHistoryCount -= 1;
			input = buildInput(keptHistoryCount);
			bytes = frameBytes(input);
		}
		if (bytes > OUTBOUND_FRAME_BUDGET_BYTES) {
			throw new OutboundFrameBudgetError(
				`history-sync input exceeds the outbound frame budget (${bytes} bytes); compact the session to shrink history, or shorten the prompt, then retry`,
			);
		}
		return input;
	}

	/** Settle the turn per the documented ordering: binding mismatch first,
	 *  then adopt, then abort-before-terminal, then OK/terminal, then the
	 *  delivery-unknown and unconfirmed-turn invalidations. */
	finish(
		outcome: SyncTurnOutcome,
		assistant: Message,
		messages: readonly Message[],
		priorConversationId?: string | null,
	): SyncFinishResult {
		const id = outcome.conversationId ?? null;
		// A rebuild EXPECTS a new conversation: only compare against a prior
		// binding when the plan continued a warm session.
		const known = this.freshConversation ? null : (priorConversationId ?? this.#conversationId);
		if (id && known && id !== known) {
			this.#coordinator.invalidate("unexpected-session-change");
			return { settled: "invalidated", reason: "unexpected-session-change" };
		}
		if (id && this.#conversationId !== id) this.#conversationId = id;
		if (outcome.aborted) {
			this.#coordinator.invalidate("interrupted");
			return { settled: "invalidated", reason: "interrupted" };
		}
		if (outcome.ok && outcome.promptTerminal && this.#coordinator.settleable) {
			// A reattached tool call finished in the old AGY session. No one
			// dispatched the reconstructed plan, so it cannot confirm a new prefix.
			if (this.#options.continuation && this.freshConversation) {
				this.#coordinator.invalidate("context-changed-while-parked");
				return { settled: "invalidated", reason: "context-changed-while-parked" };
			}
			this.#coordinator.terminal(this.#projectionOf(messages), assistant);
			return { settled: "terminal" };
		}
		if (outcome.ok && outcome.promptTerminal) {
			// Driver-confirmed delivery, but the turn was never bound (provider
			// contract violation or an unwired hook): the checkpoint cannot
			// absorb, so force the named rebuild instead of crashing terminal().
			this.#coordinator.invalidate("unsettled-terminal");
			return { settled: "invalidated", reason: "unsettled-terminal" };
		}
		// A terminal-but-failed outcome (refusal, engine error with a result
		// frame) IS confirmed delivery - only an attempted prompt that never
		// went terminal stays delivery-unknown; everything else never left.
		const reason = outcome.promptAttempted && !outcome.promptTerminal ? "delivery-unknown" : "unconfirmed-turn";
		this.#coordinator.invalidate(reason);
		return { settled: "invalidated", reason };
	}

	#projectionOf(messages: readonly Message[]): HistoryProjection {
		return projectHistory(messages);
	}

	/** Zeroed persist-contract record: digest watermark fields zeroed so a
	 *  later digest flip re-offers the backlog once, safely. Null
	 *  conversationId means the caller skips persisting. */
	record(): Omit<AgySession, 'conversationId'> & { conversationId: string | null } {
		return {
			conversationId: this.#conversationId,
			lastStepIdx: -1,
			lastMessageCount: 0,
			sync: this.#coordinator.snapshot,
		};
	}
}

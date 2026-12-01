// Steering vs the park: a user message pi delivers into its context while an
// agy turn is parked on a bridge round-trip must reach agy immediately on the
// outgoing MCP toolResult when a live, non-escalated bridge call is resolving
// (no blind continuation through old tool loops and no post-turn resurrection).
// When inline MCP delivery is unavailable (escalated calls whose HTTP response
// already returned STILL RUNNING, approval parks, or a dead turn), the
// provider falls back to late delivery after the parked turn ends (or leads a
// fresh dispatch on a dead turn), holding the watermark on failed starts and
// visibly truncating oversized stream-json steers. Synthetic ACP nudges and
// recovery notices never count as user steering.
//
// Run: npm test

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "vitest";
import { normalizeContext, type Api, type AssistantMessage, type Message, type Model, type SimpleStreamOptions, type TranscriptContext } from "@earendil-works/pi-ai";
import {
	STREAM_JSON_PROMPT_MARGIN,
	STREAM_JSON_PROMPT_CAP,
	ToolRoundTrips,
	boundaryFingerprint,
	createStreamSimple,
	isAcpSyntheticUserMessage,
} from "../src/provider.js";
import { SessionStore } from "../src/sessions.js";
import type { StreamDriver, DriverActivity, DriverTurnRequest } from "../src/driver.js";

const model: Model<Api> = {
	id: "gemini-flash",
	name: "Gemini 3.6 Flash (Medium)",
	api: "agy-bridge" as Api,
	provider: "antigravity",
	baseUrl: "agy-bridge://antigravity",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
};

const ENTRIES = [{ full: "gemini-3.6-flash", id: "gemini-flash" }];

/** Isolated cwd per test: the provider's steering cursor and the session
 *  record are keyed by `cwd:<cwd>`, so tests must not share a key. */
function tmpWorkspace(): { cwd: string; key: string } {
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-steer-"));
	return { cwd, key: `cwd:${cwd}` };
}

function stream(rtx: ToolRoundTrips, driver: StreamDriver, store: SessionStore, cwd: string, engine?: "stream-json" | "acp") {
	return createStreamSimple({
		entries: ENTRIES,
		store,
		driver,
		roundTrips: rtx,
		...(engine ? { engine } : {}),
	});
}

/** Fake driver: reentry() returns the live handle when liveReentry is set
 *  (model mid-turn on a parked bridge call); run() calls are recorded. The
 *  outcome conversation resolves at await time so tests can set it late. */
class RecordingDriver {
	seen: { opts?: DriverTurnRequest } = {};
	runCalls = 0;
	liveReentry = false;
	failRun = false;
	outcomeConv = "conv-fake";
	#handle() {
		return {
			id: "fake-turn",
			outcome: Promise.resolve().then(() => ({
				status: "OK" as const,
				response: "ok",
				finished: true,
				aborted: false,
				conversationId: this.outcomeConv,
			})),
			next: async (): Promise<DriverActivity | null> => null,
			pushExternal: (_a: DriverActivity) => {},
		};
	}
	get activeHandle() {
		return this.#handle();
	}
	kickIdle(): void {}
	reentry() {
		return this.liveReentry ? this.#handle() : null;
	}
	async run(opts: DriverTurnRequest) {
		if (this.failRun) throw new Error("boom");
		this.runCalls += 1;
		this.seen.opts = opts;
		return this.#handle();
	}
}

function toolResultMessage(callId: string, text: string): Message {
	return {
		role: "toolResult",
		toolCallId: callId,
		content: [{ type: "text", text }],
		isError: false,
		timestamp: Date.now(),
	} as unknown as Message;
}

function toolUseMessage(callId: string): Message {
	return {
		role: "assistant",
		content: [{ type: "toolCall", id: callId, name: "bash", arguments: "{}" }],
		timestamp: Date.now(),
	} as unknown as Message;
}

function userMessage(text: string, images?: Array<{ data: string; mimeType: string }>): Message {
	const content: Array<Record<string, string>> = [{ type: "text", text }];
	for (const img of images ?? []) content.push({ type: "image", data: img.data, mimeType: img.mimeType });
	return { role: "user", content, timestamp: Date.now() } as unknown as Message;
}

async function drain(streamSimple: ReturnType<typeof createStreamSimple>, context: TranscriptContext, cwd: string): Promise<AssistantMessage[]> {
	const errors: AssistantMessage[] = [];
	const stream = streamSimple(model, context, { cwd } as unknown as SimpleStreamOptions);
	for await (const ev of stream) {
		if (ev.type === "error") errors.push(ev.error);
	}
	return errors;
}

const STEER = "And amend the spaces if they are missing";

function rtFor(d: RecordingDriver, escalateAfterMs = 5_000): ToolRoundTrips {
	return new ToolRoundTrips(d as unknown as StreamDriver, undefined, { escalateAfterMs });
}

type RoundTripResult = Awaited<ReturnType<ToolRoundTrips["onToolCall"]>>;

function resolvedText(res: RoundTripResult): string {
	assert.ok(!("escalated" in res), "expected inline bridge tool result, not escalated sentinel");
	return res.content
		.filter((b): b is { type: "text"; text: string } => b.type === "text")
		.map((b) => b.text)
		.join("\n");
}

function resolvedImages(res: RoundTripResult): Array<{ data: string; mimeType: string }> {
	assert.ok(!("escalated" in res), "expected inline bridge tool result, not escalated sentinel");
	return res.content
		.filter((b): b is { type: "image"; data: string; mimeType: string } => b.type === "image")
		.map(({ data, mimeType }) => ({ data, mimeType }));
}

test("steering: a user message landing mid-park is delivered inline on the live MCP toolResult", async () => {
	const d = new RecordingDriver();
	d.liveReentry = true;
	d.outcomeConv = "conv-b";
	const { cwd, key } = tmpWorkspace();
	const store = new SessionStore(path.join(cwd, "sessions.json"));
	const rt = rtFor(d);
	const callPromise = rt.onToolCall("c1", "bash", {}, new AbortController().signal);
	rt.stampConversation("conv-b");

	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "pushed to origin"), userMessage(STEER)],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, store, cwd), context, cwd);
	const res = await callPromise;
	// Delivered immediately on the outgoing MCP toolResult — no post-turn run().
	assert.equal(d.runCalls, 0);
	const text = resolvedText(res);
	assert.match(text, /pushed to origin/);
	assert.match(text, /User steering message/);
	assert.match(text, new RegExp(STEER));
	assert.equal(errors.length, 0);
	assert.equal(store.get(key)?.lastMessageCount, 2);
});

test("steering: a plain continuation without a user message starts no late run", async () => {
	const d = new RecordingDriver();
	d.liveReentry = true;
	const { cwd } = tmpWorkspace();
	const rt = rtFor(d);
	const callPromise = rt.onToolCall("c1", "bash", {}, new AbortController().signal);

	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "pushed to origin")],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, new SessionStore(path.join(cwd, "sessions.json")), cwd), context, cwd);
	assert.equal(d.runCalls, 0);
	assert.equal(resolvedText(await callPromise), "pushed to origin");
	assert.equal(errors.length, 0);
});

test("steering: image blocks ride the inline MCP toolResult delivery", async () => {
	const d = new RecordingDriver();
	d.liveReentry = true;
	d.outcomeConv = "conv-b";
	const { cwd } = tmpWorkspace();
	const rt = rtFor(d);
	const callPromise = rt.onToolCall("c1", "bash", {}, new AbortController().signal);
	rt.stampConversation("conv-b");
	const IMG = { data: "aWNvbg==", mimeType: "image/png" };

	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "pushed"), userMessage(STEER, [IMG])],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, new SessionStore(path.join(cwd, "sessions.json")), cwd), context, cwd);
	const res = await callPromise;
	assert.equal(d.runCalls, 0);
	assert.deepEqual(resolvedImages(res), [IMG]);
	assert.match(resolvedText(res), new RegExp(STEER));
	assert.equal(errors.length, 0);
});

test("steering: several steered messages join a single inline steering note", async () => {
	const d = new RecordingDriver();
	d.liveReentry = true;
	d.outcomeConv = "conv-b";
	const { cwd } = tmpWorkspace();
	const rt = rtFor(d);
	const callPromise = rt.onToolCall("c1", "bash", {}, new AbortController().signal);
	rt.stampConversation("conv-b");

	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "pushed"), userMessage("first note"), userMessage(STEER)],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, new SessionStore(path.join(cwd, "sessions.json")), cwd), context, cwd);
	const text = resolvedText(await callPromise);
	assert.equal(d.runCalls, 0);
	assert.match(text, new RegExp(`first note\\n\\n${STEER}`));
	assert.equal(errors.length, 0);
});

test("steering: a stranded escalated result and a steer combine into one late prompt", async () => {
	const d = new RecordingDriver();
	d.liveReentry = true;
	d.outcomeConv = "conv-b";
	const { cwd } = tmpWorkspace();
	const rt = rtFor(d, 30);
	const escalated = rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
	assert.deepEqual(await escalated, { escalated: true, callId: "c1", name: "ask_user_question" });
	rt.stampConversation("conv-b");

	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "USER ANSWER"), userMessage(STEER)],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, new SessionStore(path.join(cwd, "sessions.json")), cwd), context, cwd);
	assert.equal(d.runCalls, 1);
	const prompt = d.seen.opts?.prompt ?? "";
	assert.match(prompt, /Late tool delivery/);
	assert.match(prompt, /USER ANSWER/);
	assert.match(prompt, new RegExp(STEER));
	assert.equal(d.seen.opts?.conversationId, "conv-b");
	assert.equal(errors.length, 0);
});

test("steering: a failed late start on an escalated park holds the watermark and boundary so the digest re-offers the steer", async () => {
	const d = new RecordingDriver();
	d.liveReentry = true;
	d.failRun = true;
	d.outcomeConv = "conv-x";
	const { cwd, key } = tmpWorkspace();
	const store = new SessionStore(path.join(cwd, "sessions.json"));
	store.set(key, { conversationId: "conv-x", lastStepIdx: -1, lastMessageCount: 1 });
	const rt = rtFor(d, 30);
	// Escalated call: HTTP response already returned STILL RUNNING, so steering
	// cannot ride inline and must use the post-outcome redelivery fallback.
	const escalated = rt.onToolCall("c1", "bash", {}, new AbortController().signal);
	assert.deepEqual(await escalated, { escalated: true, callId: "c1", name: "bash" });

	const steerMsg = userMessage(STEER);
	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "pushed"), steerMsg],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, store, cwd), context, cwd);
	// The late run never started: the settle must not claim the steer, and
	// the held boundary must match the last claimed message or the next turn
	// misreads the transcript as mutated and resets the delta to full history.
	assert.equal(d.runCalls, 0);
	const rec = store.get(key);
	assert.ok(rec);
	assert.equal(rec.conversationId, "conv-x");
	assert.equal(rec.lastMessageCount, 1);
	const normalized = context.messages as Message[];
	assert.equal(rec.digestBoundary, boundaryFingerprint(normalized[0]));
	assert.equal(errors.length, 0);
});

test("steering: a steer from an earlier park of a chain is delivered inline once on a later pass", async () => {
	const d = new RecordingDriver();
	d.outcomeConv = "conv-c";
	const { cwd, key } = tmpWorkspace();
	const store = new SessionStore(path.join(cwd, "sessions.json"));

	// Pass 0: the fresh dispatch that started the turn (prompt ends at index 1).
	const rt0 = rtFor(d);
	{
		const context: TranscriptContext = normalizeContext({
			systemPrompt: undefined,
			messages: [userMessage("remove the fingerprint from the footer")],
		});
		const errors = await drain(stream(rt0, d as unknown as StreamDriver, store, cwd), context, cwd);
		assert.equal(d.runCalls, 1);
		assert.equal(errors.length, 0);
	}
	assert.equal(store.get(key)?.lastMessageCount, 1);

	// Pass 2: the steer landed during the FIRST park (c1, already resolved
	// by its own earlier pass); c2 is the pending park this pass resolves.
	// The dispatch cursor finds the steer and attaches it inline to c2's result.
	d.liveReentry = true;
	const rt2 = rtFor(d);
	const c2Promise = rt2.onToolCall("c2", "bash", {}, new AbortController().signal);
	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [
			userMessage("remove the fingerprint from the footer"),
			toolUseMessage("c1"),
			toolResultMessage("c1", "pushed"),
			userMessage(STEER),
			toolUseMessage("c2"),
			toolResultMessage("c2", "pushed again"),
		],
	});
	const errors = await drain(stream(rt2, d as unknown as StreamDriver, store, cwd), context, cwd);
	assert.equal(d.runCalls, 1);
	assert.match(resolvedText(await c2Promise), new RegExp(STEER));
	assert.equal(errors.length, 0);
	assert.equal(store.get(key)?.lastMessageCount, 6);

	// Pass 3: a subsequent park in the same turn must NOT re-deliver STEER.
	const rt3 = rtFor(d);
	const c3Promise = rt3.onToolCall("c3", "bash", {}, new AbortController().signal);
	const context3: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [
			...(context.messages as Message[]),
			toolUseMessage("c3"),
			toolResultMessage("c3", "third output"),
		],
	});
	const errors3 = await drain(stream(rt3, d as unknown as StreamDriver, store, cwd), context3, cwd);
	assert.equal(d.runCalls, 1);
	assert.equal(resolvedText(await c3Promise), "third output");
	assert.equal(errors3.length, 0);
});

test("steering: a steer leads the fresh dispatch when the parked turn is already gone", async () => {
	const d = new RecordingDriver();
	d.outcomeConv = "conv-d";
	const { cwd, key } = tmpWorkspace();
	const store = new SessionStore(path.join(cwd, "sessions.json"));
	store.set(key, { conversationId: "conv-d", lastStepIdx: -1, lastMessageCount: 1 });
	const rt = rtFor(d);
	rt.onToolCall("c1", "bash", {}, new AbortController().signal);

	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "pushed"), userMessage(STEER)],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, store, cwd), context, cwd);
	// No live turn to re-enter: the steer becomes the fresh dispatch's own
	// prompt against the bound conversation instead of an error stop.
	assert.equal(d.runCalls, 1);
	assert.equal(d.seen.opts?.prompt, STEER);
	assert.equal(d.seen.opts?.conversationId, "conv-d");
	assert.equal(errors.length, 0);
	assert.equal(store.get(key)?.lastMessageCount, 2);
});

test("steering: an oversized steer on an escalated fallback is visibly truncated on stream-json", async () => {
	const d = new RecordingDriver();
	d.liveReentry = true;
	d.outcomeConv = "conv-s";
	const { cwd } = tmpWorkspace();
	const rt = rtFor(d, 30);
	const escalated = rt.onToolCall("c1", "bash", {}, new AbortController().signal);
	assert.deepEqual(await escalated, { escalated: true, callId: "c1", name: "bash" });
	rt.stampConversation("conv-s");
	const big = "y".repeat(STREAM_JSON_PROMPT_CAP + 8_192);

	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "pushed"), userMessage(big)],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, new SessionStore(path.join(cwd, "sessions.json")), cwd, "stream-json"), context, cwd);
	assert.equal(d.runCalls, 1);
	const prompt = d.seen.opts?.prompt ?? "";
	assert.match(prompt, /^\[truncated\]/);
	assert.ok(Buffer.byteLength(prompt, "utf8") <= STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN);
	assert.equal(errors.length, 0);
});

test("steering: synthetic ACP nudges and recovery notices are ignored (no self-wakeup, no inline hijack)", async () => {
	const gentleNudge = [
		"This is an efficiency nudge to compress early and keep context lean — not an overflow warning.",
		"",
		"Context breakdown: 52.0K tool | 8.1K text",
		"",
		"Compressible ranges (1, oldest first):",
		"  m00010–m00040  31 msgs  42.0K [tool 90% | text 10%]",
	].join("\n");
	const emergencyNudge = [
		"⚠️ Context limit reached — compress now. Prioritize consumed tool outputs.",
		"",
		"Context breakdown: 180.0K tool",
		"",
		"Compressible ranges (1, oldest first):",
		"  m00010–m00040  31 msgs  90.0K [tool 90% | text 10%]",
	].join("\n");
	const tier2Nudge = [
		"Context breakdown: 40.0K summaries",
		"",
		"[TIER 2 DISTILLATION TRIGGER]",
		"Target tier-1 blocks to distill (5):",
		'  b1  20 msgs  12.0K→1.2K  "old work"',
	].join("\n");
	const recoveryNotice =
		"[ACP recovery notice] Your previous turn ended in degenerate generation: its output contained 50 consecutive repetitions.";

	assert.equal(isAcpSyntheticUserMessage(gentleNudge), true);
	assert.equal(isAcpSyntheticUserMessage(emergencyNudge), true);
	assert.equal(isAcpSyntheticUserMessage(tier2Nudge), true);
	assert.equal(isAcpSyntheticUserMessage(recoveryNotice), true);
	assert.equal(isAcpSyntheticUserMessage("Please compress the older context breakdown if needed."), false);
	assert.equal(isAcpSyntheticUserMessage(STEER), false);

	// Neither live inline park nor escalated fallback should treat ACP nudges as steering.
	const d = new RecordingDriver();
	d.liveReentry = true;
	d.outcomeConv = "conv-acp";
	const { cwd } = tmpWorkspace();
	const rt = rtFor(d);
	const callPromise = rt.onToolCall("c1", "bash", {}, new AbortController().signal);
	rt.stampConversation("conv-acp");

	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [toolResultMessage("c1", "committed 8c4a285"), userMessage(gentleNudge)],
	});
	const errors = await drain(stream(rt, d as unknown as StreamDriver, new SessionStore(path.join(cwd, "sessions.json")), cwd), context, cwd);
	assert.equal(d.runCalls, 0);
	assert.equal(resolvedText(await callPromise), "committed 8c4a285");
	assert.equal(errors.length, 0);
});

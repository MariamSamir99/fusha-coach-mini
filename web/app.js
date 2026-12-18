// FushaCoach Mini - browser side. Records one word as a 16-bit WAV (no codec needed on the server),
// sends it to POST /api/check with the chosen prompt, and shows the decision the pipeline returns.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const MAX_SEC = 4;        // recording stops by itself after 4 s (one word takes 1-3 s)
  const MIN_SEC = 0.3;
  const MAX_UPLOAD = 10 * 1024 * 1024;

  const state = { contrasts: [], prompts: [], contrast: "H", idx: 0, busy: false, rec: null, audioUrl: null, player: null, last: null };

  const ICONS = {
    correct: '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
    needs_practice: '<svg viewBox="0 0 24 24"><path d="M12 7v6M12 17h.01"/></svg>',
    uncertain: '<svg viewBox="0 0 24 24"><path d="M9.2 9a3 3 0 1 1 4.3 2.7c-.9.4-1.5 1.1-1.5 2.1M12 17.5h.01"/></svg>',
    wrong_word: '<svg viewBox="0 0 24 24"><path d="M7 7l10 10M17 7L7 17"/></svg>',
    error: '<svg viewBox="0 0 24 24"><path d="M12 7v6M12 17h.01"/></svg>',
  };

  // ------------------------------------------------------------------ words
  const list = () => state.prompts.filter((p) => p.contrast === state.contrast);
  const current = () => list()[state.idx];

  function renderTabs() {
    $("contrasts").innerHTML = state.contrasts.map((c) =>
      `<button type="button" role="tab" data-c="${c.id}" aria-selected="${c.id === state.contrast}">` +
      `<b>${c.label_html}</b><small>${c.pair}</small></button>`).join("");
    $("contrasts").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      if (state.busy) return;
      stopRecording(true);
      state.contrast = b.dataset.c; state.idx = 0; render();
    }));
  }

  function render() {
    const p = current(); const n = list().length;
    $("word").innerHTML = p.word_html;
    $("focus").innerHTML = `Focus sound <b>${p.target_html}</b> &middot; word ${state.idx + 1} of ${n}`;
    $("dots").innerHTML = list().map((_, i) => `<i class="${i === state.idx ? "on" : ""}"></i>`).join("");
    $("contrasts").querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.c === state.contrast)));
    hideResult();
    setStatus("Tap the button, say the word once, tap again");
  }

  function move(step) {
    if (state.busy) return;
    stopRecording(true);
    const n = list().length;
    state.idx = (state.idx + step + n) % n;
    render();
  }

  // ------------------------------------------------------------------ status helpers
  function setStatus(text, live = false) { const s = $("status"); s.textContent = text; s.classList.toggle("live", live); }
  function setButton(mode) {
    const b = $("rec");
    b.classList.toggle("recording", mode === "recording");
    b.classList.toggle("busy", mode === "busy");
    b.setAttribute("aria-label", mode === "recording" ? "Stop recording" : "Start recording");
    $("meter").classList.toggle("on", mode === "recording");
    if (mode !== "recording") $("level").style.width = "0";
  }

  // ------------------------------------------------------------------ recording (Web Audio -> WAV)
  async function startRecording() {
    if (state.busy || state.rec) return;
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Recording only works when the page is opened as http://localhost:7860 (or over https). " +
        "You can still upload an audio file.");
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (e) {
      const why = {
        NotAllowedError: "Microphone access is blocked. Allow it from the icon in the address bar, then tap the button again.",
        NotFoundError: "No microphone was found. Connect one, or upload an audio file instead.",
        NotReadableError: "The microphone is being used by another app. Close it and try again.",
      }[e.name] || `The microphone could not be started (${e.name}). You can upload an audio file instead.`;
      showError(why);
      return;
    }
    hideResult();
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    if (ctx.state === "suspended") await ctx.resume();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const rec = { stream, ctx, src, proc, chunks: [], t0: performance.now(), timer: null };
    proc.onaudioprocess = (e) => {
      const d = e.inputBuffer.getChannelData(0);
      rec.chunks.push(new Float32Array(d));
      let s = 0; for (let i = 0; i < d.length; i++) s += d[i] * d[i];
      $("level").style.width = `${Math.min(100, Math.sqrt(s / d.length) * 400)}%`;
    };
    src.connect(proc); proc.connect(ctx.destination);
    rec.timer = setInterval(() => {
      const t = (performance.now() - rec.t0) / 1000;
      setStatus(`Recording ${t.toFixed(1)} s  ·  tap to stop`, true);
      if (t >= MAX_SEC) stopRecording(false);
    }, 100);
    state.rec = rec;
    setButton("recording");
    setStatus("Recording 0.0 s  ·  tap to stop", true);
  }

  async function stopRecording(discard) {
    const rec = state.rec; if (!rec) return;
    state.rec = null; clearInterval(rec.timer);
    try { rec.proc.disconnect(); rec.src.disconnect(); } catch (_) { /* already disconnected */ }
    rec.stream.getTracks().forEach((t) => t.stop());
    const rate = rec.ctx.sampleRate;
    rec.ctx.close().catch(() => {});
    setButton("idle");
    if (discard) return;
    const total = rec.chunks.reduce((a, c) => a + c.length, 0);
    if (total / rate < MIN_SEC) {
      showError("That recording was too short. Tap the button, say the whole word, then tap again.");
      setStatus("Tap the button, say the word once, tap again");
      return;
    }
    const pcm = new Float32Array(total); let o = 0;
    for (const c of rec.chunks) { pcm.set(c, o); o += c.length; }
    send(encodeWav(pcm, rate), "recording.wav");
  }

  function encodeWav(samples, rate) {
    const buf = new ArrayBuffer(44 + samples.length * 2); const v = new DataView(buf);
    const str = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
    str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
    str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    str(36, "data"); v.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  // ------------------------------------------------------------------ server call
  async function send(blob, name) {
    state.busy = true; setButton("busy"); setStatus("Checking your pronunciation...");
    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    state.audioUrl = URL.createObjectURL(blob);
    const form = new FormData();
    form.append("prompt_id", current().id);
    form.append("audio", blob, name);
    let res, body = {};
    try {
      res = await fetch("/api/check", { method: "POST", body: form });
      body = await res.json().catch(() => ({}));
    } catch (_) {
      finish();
      showError("The app server is not answering. Check that it is still running, then reload this page.");
      return;
    }
    finish();
    if (!res.ok) { showError(body.error || `The server answered with error ${res.status}. Please try again.`); return; }
    showResult(body);
  }

  function finish() {
    state.busy = false; setButton("idle");
    setStatus("Tap the button to record again");
  }

  // ------------------------------------------------------------------ result
  const pct = (x) => `${Math.round(x * 100)}%`;
  function hideResult() { $("result").hidden = true; stopPlayback(); }

  function showResult(r) {
    const p = current(); state.last = r;
    const el = $("result");
    el.className = `result ${r.decision}`; el.hidden = false;
    $("icon").innerHTML = ICONS[r.decision];
    $("title").textContent = r.title;
    $("message").textContent = r.message;
    // a recording that did not sound like the word is not scored: no gauge, no tip
    const scored = r.decision !== "wrong_word";
    ["gaugeBlock", "tip"].forEach((id) => { $(id).hidden = !scored; });
    ["waveBlock", "detailsBlock"].forEach((id) => { $(id).hidden = false; });

    $("pct").textContent = pct(r.p_mis);
    $("fill").style.width = pct(r.p_mis);
    $("line").style.left = `calc(${pct(r.threshold)} - 1px)`;
    const lo = Math.max(0, r.threshold - r.band), hi = Math.min(1, r.threshold + r.band);
    $("band").style.left = pct(lo); $("band").style.width = `${((hi - lo) * 100).toFixed(1)}%`;
    $("band").hidden = r.band <= 0;
    $("lineLabel").textContent = `decision line ${pct(r.threshold)}` + (r.band > 0 ? ` (unsure within ±${pct(r.band)})` : "");

    $("tip").innerHTML = `<b>Tip</b>&nbsp; ${r.tip_html}`;
    $("waveLabel").innerHTML = !scored ? "Your recording"
      : r.target_found
      ? `Your recording. Shaded: where the recogniser heard ${p.target_html}`
      : `Your recording. ${p.target_html} was not recognised; shaded where it was expected`;
    drawWave();

    const d = r.details; const ms = d.latency_ms; const wc = r.word_check;
    $("details").innerHTML = [
      ...(wc ? [["Word check", `${wc.passed ? "passed" : "not the word"} (score ${wc.score.toFixed(2)}; closest other word `
        + `<bdi dir="rtl" lang="ar">${esc(wc.closest_other)}</bdi> ${wc.closest_other_score.toFixed(2)})`]] : []),
      ...(r.trimmed ? [["Silence", "trimmed before scoring"]] : []),
      ...(scored ? [] : [["Letter score (not used)", pct(r.p_mis)]]),
      ["Model", d.model],
      ["Decision line", `${r.threshold.toFixed(2)}, unsure band ±${r.band.toFixed(2)}`],
      ["Baseline would say", d.baseline],
      ["Expected phones", `<code>${esc(d.expected_phones)}</code>`],
      ["Recognised phones", `<code>${esc(d.recognised_phones)}</code>`],
      ["Target posterior", `p(correct) ${d.p_correct.toFixed(3)}, p(competitor) ${d.p_competitor.toFixed(3)}`],
      ["Processing time", `${Math.round(ms.total)} ms (recogniser ${Math.round(ms.inference)} ms)`],
    ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function showError(message) {
    state.last = null;
    const el = $("result");
    el.className = "result error"; el.hidden = false;
    $("icon").innerHTML = ICONS.error;
    $("title").textContent = "Could not check that";
    $("message").textContent = message;
    ["gaugeBlock", "tip", "waveBlock", "detailsBlock"].forEach((id) => { $(id).hidden = true; });
    el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function drawWave() {
    const r = state.last; if (!r) return;
    const cv = $("wave"); const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const dur = Math.max(r.duration, 0.01);
    const x0 = (r.target_start / dur) * w, x1 = (r.target_end / dur) * w;
    g.fillStyle = r.target_found ? "rgba(225, 29, 72, .18)" : "rgba(217, 119, 6, .2)";
    g.fillRect(x0, 0, Math.max(x1 - x0, 3), h);
    const lo = r.envelope.min, hi = r.envelope.max, n = hi.length, mid = h / 2;
    g.fillStyle = "#334155";
    for (let i = 0; i < n; i++) {
      const x = (i / n) * w, y1 = mid - hi[i] * mid * 0.9, y2 = mid - lo[i] * mid * 0.9;
      g.fillRect(x, y1, Math.max(w / n - 0.4, 0.6), Math.max(y2 - y1, 1));
    }
  }

  // ------------------------------------------------------------------ playback
  function stopPlayback() {
    if (state.player) { state.player.pause(); state.player = null; }
    $("play").textContent = "Play";
  }
  function togglePlayback() {
    if (state.player) { stopPlayback(); return; }
    if (!state.audioUrl) return;
    const a = new Audio(state.audioUrl); state.player = a;
    a.onended = stopPlayback;
    a.play().then(() => { $("play").textContent = "Stop"; }).catch(stopPlayback);
  }

  // ------------------------------------------------------------------ wiring
  $("rec").addEventListener("click", () => { if (state.rec) stopRecording(false); else startRecording(); });
  $("prev").addEventListener("click", () => move(-1));
  $("next").addEventListener("click", () => move(1));
  $("nextWord").addEventListener("click", () => move(1));
  $("again").addEventListener("click", () => { hideResult(); startRecording(); });
  $("play").addEventListener("click", togglePlayback);
  $("file").addEventListener("change", (e) => {
    const f = e.target.files[0]; e.target.value = "";
    if (!f || state.busy) return;
    stopRecording(true); hideResult();
    if (f.size > MAX_UPLOAD) { showError("That file is larger than 10 MB. One word needs only a few seconds of audio."); return; }
    send(f, f.name);
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select, summary") || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.code === "Space" && !e.target.closest("button")) { e.preventDefault(); $("rec").click(); }
    if (e.key === "ArrowRight") move(1);
    if (e.key === "ArrowLeft") move(-1);
  });
  window.addEventListener("resize", drawWave);

  fetch("/api/prompts").then((r) => r.json()).then((d) => {
    state.contrasts = d.contrasts; state.prompts = d.prompts;
    renderTabs(); render();
  }).catch(() => showError("Could not load the word list. Check that the app server is running, then reload."));
})();

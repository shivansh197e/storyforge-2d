(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const actionButtons = () => [byId("btn-draft"), byId("btn-approve"), byId("btn-render")];
  const episodeId = () => (byId("episode-id").value || "").trim();
  let loadSeq = 0;

  function setBusy(isBusy, activeButtonId) {
    for (const btn of actionButtons()) {
      if (!btn) continue;
      btn.disabled = isBusy;
      btn.classList.toggle("is-busy", isBusy && btn.id === activeButtonId);
    }
    for (const el of [byId("btn-new-episode"), byId("btn-refresh"), ...document.querySelectorAll(".episode-row")]) {
      if (el) el.disabled = isBusy;
    }
  }

  function showError(message) {
    byId("error-text").textContent = message;
    byId("error-banner").hidden = false;
  }

  function clearError() {
    byId("error-text").textContent = "";
    byId("error-banner").hidden = true;
  }

  function setStatus(message, payload) {
    byId("status").textContent = message;
    if (payload !== undefined) {
      byId("json-output").textContent = JSON.stringify(payload, null, 2);
    }
  }

  function stateClass(state) {
    const normalized = String(state || "").toUpperCase();
    if (normalized === "DRAFT") return "status-draft";
    if (normalized === "APPROVED") return "status-approved";
    if (normalized === "MASTERED") return "status-mastered";
    if (normalized === "FAILED" || normalized === "ERROR") return "status-error";
    return "status-idle";
  }

  function updateStepper(state) {
    const normalized = String(state || "").toUpperCase();
    const steps = document.querySelectorAll(".stepper .step");
    let activeStage = 1;
    let completedThrough = 0;

    if (normalized === "DRAFT") {
      activeStage = 2;
      completedThrough = 1;
    } else if (normalized === "APPROVED") {
      activeStage = 4;
      completedThrough = 3;
    } else if (normalized === "MASTERED") {
      activeStage = 0;
      completedThrough = 4;
    }

    for (const step of steps) {
      const stage = Number(step.dataset.stage);
      step.classList.toggle("is-done", stage <= completedThrough);
      step.classList.toggle("is-active", stage === activeStage);
    }
  }

  function setStateBadge(state) {
    const label = state ? String(state).toUpperCase() : "IDLE";
    const pill = byId("kpi-state");
    pill.textContent = label;
    pill.className = `status-pill ${stateClass(label)}`;
    updateStepper(label);
  }

  function updateTelemetry() {
    const text = byId("script").value || "";
    const trimmed = text.trim();
    const lines = trimmed ? text.split(/\r?\n/).length : 0;
    const words = trimmed ? trimmed.split(/\s+/).length : 0;
    const totalSeconds = Math.round((words / 145) * 60);
    const mins = Math.floor(totalSeconds / 60);
    const secs = String(totalSeconds % 60).padStart(2, "0");

    byId("telemetry-lines").textContent = `${lines} lines`;
    byId("telemetry-words").textContent = `${words} words`;
    byId("telemetry-runtime").textContent = `Est. ${mins}:${secs} @ 145 WPM`;
  }

  function setVideoReady(videoUrl) {
    const download = byId("download-link");
    const emptyOverlay = byId("monitor-empty");
    if (videoUrl) {
      emptyOverlay.hidden = true;
      download.href = videoUrl;
      download.download = `${episodeId() || "episode"}.mp4`;
      download.hidden = false;
    } else {
      emptyOverlay.hidden = false;
      download.hidden = true;
    }
  }

  async function readJson(response) {
    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }
    if (!response.ok) {
      const detail = data && data.detail ? data.detail : response.statusText || "Request failed";
      throw new Error(detail);
    }
    return data ?? {};
  }

  async function fetchJson(url) {
    const response = await fetch(url);
    return readJson(response);
  }

  function renderEpisodeList(episodes) {
    const container = byId("episode-list");
    container.innerHTML = "";
    if (!episodes.length) {
      const empty = document.createElement("div");
      empty.className = "empty-row";
      empty.textContent = "No saved episodes yet.";
      container.appendChild(empty);
      return;
    }

    const currentId = episodeId();
    for (const item of episodes) {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "episode-row";
      row.setAttribute("role", "listitem");
      if (item.episode_id === currentId) {
        row.classList.add("is-selected");
      }

      const idSpan = document.createElement("span");
      idSpan.className = "episode-row-id";
      idSpan.textContent = item.episode_id;

      const pill = document.createElement("span");
      pill.className = `status-pill ${stateClass(item.state)}`;
      pill.textContent = item.state;

      row.appendChild(idSpan);
      row.appendChild(pill);
      row.addEventListener("click", () => {
        byId("episode-id").value = item.episode_id;
        loadEpisode(item.episode_id, Boolean(item.has_video));
      });
      container.appendChild(row);
    }
  }

  function flattenShots(storyboard) {
    const shots = [];
    for (const act of storyboard.acts || []) {
      for (const scene of act.scenes || []) {
        for (const shot of scene.shots || []) {
          shots.push(shot);
        }
      }
    }
    return shots;
  }

  function renderStoryboard(storyboard) {
    const shotCount = Number(storyboard.shot_count || 0);
    const totalDur = Number(storyboard.total_duration_sec || 0).toFixed(1);
    byId("kpi-shots").textContent = String(shotCount);
    byId("filmstrip-summary").textContent =
      `STORYBOARD \u00B7 ${shotCount} SHOTS \u00B7 ${totalDur}S`;

    const track = byId("filmstrip-track");
    track.innerHTML = "";
    const shots = flattenShots(storyboard);
    if (!shots.length) {
      const empty = document.createElement("div");
      empty.className = "filmstrip-empty";
      empty.textContent = "Approve & compile a script to inspect storyboard shots.";
      track.appendChild(empty);
      return;
    }

    for (const shot of shots) {
      const tile = document.createElement("article");
      tile.className = "shot-tile";

      const top = document.createElement("div");
      top.className = "shot-tile-top";
      const idEl = document.createElement("span");
      idEl.className = "shot-id";
      idEl.textContent = shot.shot_id;
      const durEl = document.createElement("span");
      durEl.className = "shot-dur tabular";
      durEl.textContent = `${Number(shot.duration_sec).toFixed(1)}s`;
      top.appendChild(idEl);
      top.appendChild(durEl);

      const meta = document.createElement("div");
      meta.className = "shot-meta";
      const bgEl = document.createElement("span");
      bgEl.textContent = shot.background_id;
      const camEl = document.createElement("span");
      camEl.className = "tabular";
      const zStart = Number(shot.camera?.zoom_start ?? 1).toFixed(2);
      const zEnd = Number(shot.camera?.zoom_end ?? 1).toFixed(2);
      camEl.textContent = `${zStart}x-${zEnd}x`;
      meta.appendChild(bgEl);
      meta.appendChild(camEl);

      const line = document.createElement("p");
      line.className = "shot-line";
      const firstDialogue = shot.dialogue && shot.dialogue[0] ? shot.dialogue[0].text : "";
      line.textContent = firstDialogue || "No dialogue";

      tile.appendChild(top);
      tile.appendChild(meta);
      tile.appendChild(line);
      track.appendChild(tile);
    }
  }

  async function refreshEpisodes() {
    const data = await fetchJson("/api/episodes");
    renderEpisodeList(data.episodes || []);
    return data.episodes || [];
  }

  async function refreshStylePacks() {
    const select = byId("style-pack");
    try {
      const data = await fetchJson("/api/style-packs");
      const packs = data.packs || [];
      if (!packs.length) return;
      const previous = select.value;
      select.innerHTML = "";
      for (const pack of packs) {
        const option = document.createElement("option");
        option.value = pack.id;
        option.textContent = pack.source === "private" ? `${pack.name} (Private)` : pack.name;
        select.appendChild(option);
      }
      if ([...select.options].some((o) => o.value === previous)) {
        select.value = previous;
      }
    } catch {
      // Keep built-in pebble-chibi fallback option when offline discovery fails.
    }
  }

  async function syncAniCraftDownload(id, seq) {
    const link = byId("download-anicraft");
    if (!link) return;
    if (!id) {
      link.classList.add("hidden");
      return;
    }
    const url = `/api/episodes/${encodeURIComponent(id)}/anicraft`;
    try {
      const response = await fetch(url);
      if ((seq !== undefined && seq !== loadSeq) || episodeId() !== id) return;
      if (response.ok) {
        link.href = `${url}?t=${Date.now()}`;
        link.download = `${id}.anicraft`;
        link.classList.remove("hidden");
      } else {
        link.classList.add("hidden");
      }
    } catch {
      link.classList.add("hidden");
    }
  }

  async function loadStudioInfo() {
    try {
      const info = await fetchJson("/api/studio/info");
      const badge = byId("mode-badge");
      const mode = String(info.mode || "OFFLINE").toUpperCase();
      badge.textContent = mode;
      badge.classList.toggle("is-live", mode === "LIVE");
      const backendBadge = byId("backend-badge");
      if (backendBadge) {
        const backend = String(info.render_backend || "ffmpeg").toLowerCase();
        backendBadge.textContent = backend === "anicraft" ? "AniCraft" : "FFmpeg";
      }
    } catch {
      // Keep default OFFLINE / FFmpeg badges.
    }
  }

  function resetEpisodeView({ clearScript = true } = {}) {
    if (clearScript) {
      byId("script").value = "";
      updateTelemetry();
    }
    byId("kpi-shots").textContent = "0";
    byId("kpi-visemes").textContent = "0";
    byId("json-output").textContent = "{}";
    setStateBadge("");
    renderStoryboard({ shot_count: 0, total_duration_sec: 0, acts: [] });
    const video = byId("video");
    video.removeAttribute("src");
    video.load();
    setVideoReady(null);
    const anicraftLink = byId("download-anicraft");
    if (anicraftLink) anicraftLink.classList.add("hidden");
  }

  async function loadEpisode(id, hasVideoHint, options = {}) {
    if (!id) return;
    const seq = ++loadSeq;
    clearError();
    resetEpisodeView({ clearScript: !options.preserveScript });
    try {
      const [statusData, storyboard] = await Promise.all([
        fetchJson(`/api/episodes/${encodeURIComponent(id)}/status`),
        fetchJson(`/api/episodes/${encodeURIComponent(id)}/storyboard`),
      ]);
      if (seq !== loadSeq || episodeId() !== id) return;
      setStateBadge(statusData.state);
      renderStoryboard(storyboard);
      setStatus(`Loaded ${id} (${statusData.state}).`, statusData);

      const hasVideo = hasVideoHint || statusData.state === "MASTERED";
      if (hasVideo) {
        const url = `/api/episodes/${encodeURIComponent(id)}/video`;
        const videoSrc = `${url}?t=${Date.now()}`;
        const video = byId("video");
        video.src = videoSrc;
        video.load();
        setVideoReady(videoSrc);
        await syncAniCraftDownload(id, seq);
      }
      if (!options.skipListRefresh) {
        await refreshEpisodes();
      }
    } catch (error) {
      if (seq !== loadSeq || episodeId() !== id) return;
      showError(error.message);
      setStatus(error.message);
    }
  }

  async function refreshCurrent() {
    clearError();
    const episodes = await refreshEpisodes();
    const id = episodeId();
    const match = episodes.find((item) => item.episode_id === id);
    if (match) {
      await loadEpisode(id, Boolean(match.has_video), {
        skipListRefresh: true,
        preserveScript: true,
      });
    } else {
      resetEpisodeView({ clearScript: false });
      setStatus("Ready.");
    }
  }

  function buttonIdForAction(action) {
    if (action.name === "draftStory") return "btn-draft";
    if (action.name === "approveScript") return "btn-approve";
    if (action.name === "renderEpisode") return "btn-render";
    return "";
  }

  async function runAction(action) {
    clearError();
    setBusy(true, buttonIdForAction(action));
    try {
      await action();
    } catch (error) {
      showError(error.message);
      setStatus(error.message);
    } finally {
      setBusy(false, "");
    }
  }

  async function onDrafted(data) {
    resetEpisodeView({ clearScript: false });
    byId("script").value = data.formatted_script || "";
    updateTelemetry();
    setStateBadge(data.state_name);
    setStatus(`Drafted script for ${data.episode_id}.`, data);
    await refreshEpisodes();
  }

  async function onApproved(data) {
    setStateBadge(data.state_name);
    byId("kpi-shots").textContent = String(data.shot_count ?? 0);
    setStatus(`Approved ${data.episode_id} (${data.shot_count} shots).`, data);
    const id = episodeId();
    try {
      const storyboard = await fetchJson(`/api/episodes/${encodeURIComponent(id)}/storyboard`);
      if (episodeId() !== id) return;
      renderStoryboard(storyboard);
    } catch (error) {
      showError(error.message);
    }
    await refreshEpisodes();
  }

  async function onRendered(data, videoSrc) {
    setStateBadge(data.state_name);
    byId("kpi-visemes").textContent = String(data.total_visemes ?? 0);
    setVideoReady(videoSrc || data.video_url);
    setStatus(`Mastered ${data.episode_id} (${data.total_visemes} visemes).`, data);
    await syncAniCraftDownload(data.episode_id);
    await refreshEpisodes();
  }

  function startNewEpisode() {
    loadSeq += 1;
    clearError();
    const input = byId("episode-id");
    input.value = "";
    resetEpisodeView({ clearScript: true });
    setStatus("Enter a new Episode ID and draft a story.");
    input.focus();
  }

  function toggleFilmstrip() {
    const workbench = byId("workbench");
    const button = byId("btn-toggle-filmstrip");
    const collapsed = workbench.classList.toggle("filmstrip-collapsed");
    button.setAttribute("aria-expanded", String(!collapsed));
    const labelNode = button.lastChild;
    if (labelNode) {
      labelNode.textContent = collapsed ? " Expand" : " Collapse";
    }
  }

  function init() {
    byId("script").addEventListener("input", updateTelemetry);
    byId("btn-dismiss-error").addEventListener("click", clearError);
    byId("btn-refresh").addEventListener("click", () => {
      refreshCurrent().catch((error) => showError(error.message));
    });
    byId("btn-new-episode").addEventListener("click", startNewEpisode);
    byId("btn-toggle-filmstrip").addEventListener("click", toggleFilmstrip);

    updateTelemetry();
    updateStepper("");
    Promise.all([loadStudioInfo(), refreshStylePacks(), refreshEpisodes()]).catch((error) => {
      showError(error.message);
    });
  }

  window.StudioUI = {
    episodeId,
    readJson,
    runAction,
    onDrafted,
    onApproved,
    onRendered,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

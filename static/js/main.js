"use strict";

document.addEventListener("DOMContentLoaded", () => { PM.init(); });

window.PM = window.PM || {};

Object.assign(window.PM, {
  activePhase: null,
  predictTimer: null,
  DEBOUNCE_MS: 600,

  init() {
    this.activePhase = this.currentPhase;
    this._bindSliders();
    this._bindPhaseSelector();
    this._restoreChecklists();
    this._bindChecklistPersist();
    this._bindNewTaskEnter();
  },

  _bindSliders() {
    const sliders = [
      { id: "scopeCreepSlider", display: "scfDisplay" },
      { id: "phaseVelocitySlider", display: "pvDisplay" },
      { id: "defectLeakageSlider", display: "dlrDisplay" },
    ];
    sliders.forEach(({ id, display }) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener("input", () => {
        this.updateSliderDisplay(display, el.value);
        this.debouncedPredict();
      });
    });
  },

  _bindPhaseSelector() {
    const sel = document.getElementById("phaseSelector");
    if (sel) sel.addEventListener("change", () => this.debouncedPredict());
  },

  _bindNewTaskEnter() {
    const input = document.getElementById("newTaskTitle");
    if (input) {
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); this.addTask(); }
      });
    }
  },

  _toastTimer: null,

  showToast(msg, type = "info") {
    const toast = document.getElementById("toast");
    const toastMsg = document.getElementById("toastMsg");
    if (!toast || !toastMsg) return;
    const colorMap = {
      success: "border-emerald-700/40 text-emerald-300",
      error: "border-rose-700/40 text-rose-300",
      warning: "border-amber-700/40 text-amber-300",
      info: "border-accent/30 text-accent",
    };
    toast.className = toast.className
      .split(" ")
      .filter(c => !c.match(/border-(emerald|rose|amber|accent|blue)/) && !c.match(/text-(emerald|rose|amber|accent|blue)/))
      .join(" ");
    (colorMap[type] || colorMap.info).split(" ").forEach(c => toast.classList.add(c));
    toastMsg.textContent = msg;
    toast.classList.remove("hidden");
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => toast.classList.add("hidden"), 3400);
  },

  updateSliderDisplay(displayId, value) {
    const el = document.getElementById(displayId);
    if (el) el.textContent = parseFloat(value).toFixed(2);
  },

  switchPhase(phase) {
    this.activePhase = phase;
    document.querySelectorAll(".phase-tab").forEach(btn => {
      const match = btn.dataset.phase === phase;
      btn.classList.toggle("active", match);
    });
    this.phases.forEach(p => {
      const tasks = document.getElementById("tasks_" + p);
      const outcomes = document.getElementById("outcomes_" + p);
      if (tasks) tasks.classList.toggle("hidden", p !== phase);
      if (outcomes) outcomes.classList.toggle("hidden", p !== phase);
    });
    ["activePhaseName", "currentPhaseLabel"].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.textContent = phase;
    });
    const sel = document.getElementById("phaseSelector");
    if (sel) sel.value = phase;
  },

  debouncedPredict() {
    clearTimeout(this.predictTimer);
    this.predictTimer = setTimeout(() => this.runPrediction(), this.DEBOUNCE_MS);
  },

  async runPrediction() {
    if (!this.isManager) return;
    const scfEl = document.getElementById("scopeCreepSlider");
    const pvEl = document.getElementById("phaseVelocitySlider");
    const dlrEl = document.getElementById("defectLeakageSlider");
    const phEl = document.getElementById("phaseSelector");
    const notesEl = document.getElementById("trackingNotes");
    if (!scfEl || !pvEl || !dlrEl) return;
    const payload = {
      project_id: this.projectId,
      scope_creep_factor: parseFloat(scfEl.value),
      phase_velocity: parseFloat(pvEl.value),
      defect_leakage_rate: parseFloat(dlrEl.value),
      current_phase: phEl ? phEl.value : this.activePhase,
      notes: notesEl ? notesEl.value : "",
    };
    this._setPredictLoading(true);
    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        this.showToast(err.error || "Prediction request failed.", "error");
        return;
      }
      const data = await resp.json();
      this._applyPredictionResult(data, payload);
      this._appendLogEntry(data, payload);
      this.showToast("Projection updated to " + data.duration_weeks + "w", "success");
    } catch (e) {
      this.showToast("Network error during prediction.", "error");
    } finally {
      this._setPredictLoading(false);
    }
  },

  _setPredictLoading(loading) {
    const btn = document.getElementById("predictBtnText");
    const icon = document.getElementById("predictIcon");
    if (!btn || !icon) return;
    if (loading) {
      btn.textContent = "Computing...";
    } else {
      btn.textContent = "Update Prediction";
    }
  },

  _applyPredictionResult(data, payload) {
    const delta = Math.round((data.duration_weeks - this.baselineWeeks) * 10) / 10;
    const projEl = document.getElementById("projectedWeeks");
    if (projEl) {
      projEl.innerHTML = data.duration_weeks + '<span class="text-sm text-slate-500">w</span>';
    }
    const deltaTxt = document.getElementById("deltaText");
    if (deltaTxt) {
      deltaTxt.textContent = (delta >= 0 ? "+" : "") + delta + "w from baseline";
    }
    const sdlcEl = document.getElementById("sdlcLabel");
    if (sdlcEl) sdlcEl.textContent = data.sdlc_label;
    const set = (id, val) => {
      const e = document.getElementById(id);
      if (e) e.textContent = parseFloat(val).toFixed(2);
    };
    set("metricSCF", payload.scope_creep_factor);
    set("metricPV", payload.phase_velocity);
    set("metricDLR", payload.defect_leakage_rate);
  },

  _appendLogEntry(data, payload) {
    const logsEl = document.getElementById("stageLogs");
    if (!logsEl) return;
    const now = new Date();
    const timeStr = now.toLocaleString("en-GB", {
      day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit"
    });
    const entry = document.createElement("div");
    entry.className = "log-entry pl-3 py-1";
    entry.innerHTML =
      '<div class="flex items-center justify-between">' +
      '<span class="text-xs font-mono text-accent">' + data.duration_weeks + 'w</span>' +
      '<span class="text-xs text-slate-600">' + payload.current_phase + '</span>' +
      '</div>' +
      '<div class="text-xs text-slate-600 font-mono mt-0.5">' +
      'scf=' + payload.scope_creep_factor.toFixed(2) +
      ' pv=' + payload.phase_velocity.toFixed(2) +
      ' dlr=' + payload.defect_leakage_rate.toFixed(2) +
      '</div>' +
      '<div class="text-xs text-slate-700 mt-0.5">' + timeStr + '</div>';
    logsEl.insertBefore(entry, logsEl.firstChild);
  },

  async updateTaskStatus(taskId, status) {
    try {
      const resp = await fetch("/task/update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task_id: taskId, status }),
      });
      const data = await resp.json();
      if (!data.ok) { this.showToast("Could not update task.", "error"); return; }
      const row = document.getElementById("taskRow_" + taskId);
      if (row) {
        ["task-todo", "task-inprog", "task-done", "task-blocked"].forEach(c => row.classList.remove(c));
        const borderMap = { "To Do": "task-todo", "In Progress": "task-inprog", "Done": "task-done", "Blocked": "task-blocked" };
        row.classList.add(borderMap[data.status] || "task-todo");
      }
      this.showToast("Task updated to " + data.status, "success");
    } catch (e) {
      this.showToast("Network error.", "error");
    }
  },

  async assignTask(taskId, userId) {
    try {
      const resp = await fetch("/task/assign", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task_id: taskId, user_id: userId || null }),
      });
      const data = await resp.json();
      if (data.ok) {
        this.showToast(data.assigned_to ? "Assigned to " + data.assigned_to : "Unassigned", "info");
      }
    } catch (e) {
      this.showToast("Network error.", "error");
    }
  },

  async addTask() {
    const titleEl = document.getElementById("newTaskTitle");
    const priorityEl = document.getElementById("newTaskPriority");
    if (!titleEl) return;
    const title = titleEl.value.trim();
    const priority = priorityEl ? priorityEl.value : "Medium";
    if (!title) { this.showToast("Task title cannot be empty.", "warning"); return; }
    try {
      const resp = await fetch("/task/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_id: this.projectId,
          phase: this.activePhase,
          title,
          priority,
        }),
      });
      const data = await resp.json();
      if (!data.ok) { this.showToast(data.error || "Error adding task.", "error"); return; }
      this._injectTaskCard(data);
      titleEl.value = "";
      titleEl.focus();
      this.showToast("Task added successfully.", "success");
    } catch (e) {
      this.showToast("Network error.", "error");
    }
  },

  _injectTaskCard(data) {
    const container = document.getElementById("tasks_" + this.activePhase);
    if (!container) return;
    const placeholder = container.querySelector(".text-center.py-6");
    if (placeholder) placeholder.remove();
    const div = document.createElement("div");
    div.id = "taskRow_" + data.task_id;
    div.className = "card-sm p-3 task-todo";
    div.innerHTML =
      '<div class="flex items-start justify-between gap-2">' +
      '<p class="text-sm text-slate-200 font-medium">' + this._escHtml(data.title) + '</p>' +
      '</div>' +
      '<select onchange="PM.updateTaskStatus(' + data.task_id + ', this.value)" class="mt-2 w-full input-field px-2 py-1 text-xs cursor-pointer">' +
      '<option>To Do</option><option>In Progress</option><option>Done</option><option>Blocked</option>' +
      '</select>';
    container.appendChild(div);
  },

  _restoreChecklists() {
    document.querySelectorAll("[id^='check_']").forEach(checkbox => {
      const saved = localStorage.getItem("pm_" + this.projectId + "_" + checkbox.id);
      if (saved === "1") checkbox.checked = true;
    });
  },

  _bindChecklistPersist() {
    document.querySelectorAll("[id^='check_']").forEach(checkbox => {
      checkbox.addEventListener("change", () => {
        localStorage.setItem("pm_" + this.projectId + "_" + checkbox.id, checkbox.checked ? "1" : "0");
      });
    });
  },

  _escHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  },
});
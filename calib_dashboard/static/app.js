(() => {
  "use strict";

  const RAD2DEG = 180 / Math.PI;
  const STATE_POLL_MS = 180;
  const FRAME_POLL_MS = 150;
  const BACKOFF_MS = 1500;

  const state = {
    latest: null,
    selectedJoint: "LL_hip_yaw",
    jogTarget: "sync",
    stepRad: 0.05,
    cameraPreset: "iso",
    camera: {
      azimuth: 45,
      elevation: -18,
      distance: 1.25,
      lookat: [0.0, 0.0, 0.25],
    },
    camDragging: false,
    camDragMode: null, // "rotate" | "pan"
    camLastX: 0,
    camLastY: 0,
    cameraInFlight: false,
    cameraDirty: false,
    sliderDragging: false,
    sliderHoldUntil: 0,
    jogInFlight: false,
    tableInitialized: false,
    rowCache: new Map(),
    estopActive: false,
    stateInFlight: false,
    stateFailCount: 0,
    stateTimer: null,
    frameInFlight: false,
    frameFailCount: 0,
    frameTimer: null,
    activePage: "calib",
    imuMirror: false,
    serverBootId: null,
    reloading: false,
    deploy: {
      target: "sim",
      dry_run: false,
      mode: "stand",
      height: 0.454,
      vx: 0.0,
      vyaw: 0.0,
      running: false,
    },
  };

  const $ = (id) => document.getElementById(id);

  function fmtRad(v, digits = 3) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "0.000";
    return (n >= 0 ? "+" : "") + n.toFixed(digits);
  }

  function fmtDeg(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "0.0°";
    const d = n * RAD2DEG;
    return (d >= 0 ? "+" : "") + d.toFixed(1) + "°";
  }

  let toastTimer = null;
  function showToast(msg, type = "info") {
    const bar = $("toast-bar");
    bar.textContent = msg;
    bar.className = `toast-bar ${type}`;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => bar.classList.add("hidden"), 3200);
  }

  async function apiGet(url, timeoutMs = 2500) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const res = await fetch(url, { cache: "no-store", signal: ctrl.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } finally {
      clearTimeout(timer);
    }
  }

  async function apiPost(url, body = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function consistencyBadge(status) {
    if (status === "ok") return { text: "一致", cls: "badge badge-ok" };
    if (status === "reversed") return { text: "反向", cls: "badge badge-err" };
    return { text: "偏差", cls: "badge badge-warn" };
  }

  function refreshSimFrameNow() {
    if (!$("chk-auto-frame").checked) return;
    if (state.latest?.sim?.render_available === false) return;
    if (state.frameInFlight) return;

    const img = $("sim-frame-img");
    state.frameInFlight = true;
    let settled = false;

    const finish = (ok) => {
      if (settled) return;
      settled = true;
      state.frameInFlight = false;
      state.frameFailCount = ok ? 0 : state.frameFailCount + 1;
      scheduleNextFrame();
    };

    const guardTimer = setTimeout(() => finish(false), 2500);
    img.onload = () => {
      clearTimeout(guardTimer);
      finish(true);
    };
    img.onerror = () => {
      clearTimeout(guardTimer);
      finish(false);
    };
    img.src = `/api/sim_frame?t=${Date.now()}`;
  }

  function scheduleNextFrame() {
    if (state.frameTimer) clearTimeout(state.frameTimer);
    if (!$("chk-auto-frame").checked) return;
    const delay = state.frameFailCount >= 2 ? BACKOFF_MS : FRAME_POLL_MS;
    state.frameTimer = setTimeout(refreshSimFrameNow, delay);
  }

  function initJointTable(joints) {
    const tbody = $("joint-tbody");
    tbody.innerHTML = "";
    state.rowCache.clear();

    joints.forEach((j) => {
      const tr = document.createElement("tr");
      tr.dataset.joint = j.name;
      tr.innerHTML = `
        <td class="mono">${j.index + 1}</td>
        <td>
          <div class="j-zh">${j.name_zh}</div>
          <div class="j-en">${j.name}</div>
        </td>
        <td class="mono">${j.port.replace("/dev/tty", "")}/${j.motor_id}</td>
        <td class="mono"><span data-col="sim_q"></span><span class="sub-deg" data-col="sim_deg"></span></td>
        <td class="mono" data-col="real_raw"></td>
        <td class="mono"><span data-col="real_cal"></span><span class="sub-deg" data-col="real_deg"></span></td>
        <td>
          <div class="offset-ctrl">
            <button type="button" class="btn-mini" data-act="off" data-delta="-0.05">-0.05</button>
            <button type="button" class="btn-mini" data-act="off" data-delta="-0.01">-0.01</button>
            <span class="mono" data-col="offset" style="min-width:44px;text-align:center;"></span>
            <button type="button" class="btn-mini" data-act="off" data-delta="0.01">+0.01</button>
            <button type="button" class="btn-mini" data-act="off" data-delta="0.05">+0.05</button>
          </div>
        </td>
        <td><button type="button" class="btn-mini btn-sign" data-act="sign"></button></td>
        <td class="mono"><span data-col="diff_rad"></span><span class="sub-deg" data-col="diff_deg"></span></td>
        <td><span data-col="badge" class="badge"></span></td>
        <td><button type="button" class="btn-mini btn-align" data-act="align">对齐</button></td>
      `;

      tr.addEventListener("click", (ev) => {
        const btn = ev.target.closest("button");
        selectJoint(j.name);
        if (!btn) return;
        ev.stopPropagation();
        const act = btn.dataset.act;
        if (act === "off") {
          calibrateJoint(j.name, { delta_offset: parseFloat(btn.dataset.delta) });
        } else if (act === "sign") {
          const cur = state.latest?.joints?.find((x) => x.name === j.name);
          calibrateJoint(j.name, { sign: cur && cur.sign === 1 ? -1 : 1 });
        } else if (act === "align") {
          calibrateJoint(j.name, { action: "align_to_sim" });
        }
      });

      tbody.appendChild(tr);
      state.rowCache.set(j.name, {
        tr,
        sim_q: tr.querySelector('[data-col="sim_q"]'),
        sim_deg: tr.querySelector('[data-col="sim_deg"]'),
        real_raw: tr.querySelector('[data-col="real_raw"]'),
        real_cal: tr.querySelector('[data-col="real_cal"]'),
        real_deg: tr.querySelector('[data-col="real_deg"]'),
        offset: tr.querySelector('[data-col="offset"]'),
        signBtn: tr.querySelector('[data-act="sign"]'),
        diff_rad: tr.querySelector('[data-col="diff_rad"]'),
        diff_deg: tr.querySelector('[data-col="diff_deg"]'),
        badge: tr.querySelector('[data-col="badge"]'),
      });
    });

    state.tableInitialized = true;
    if (!joints.some((j) => j.name === state.selectedJoint) && joints.length > 0) {
      selectJoint(joints[0].name);
    } else {
      selectJoint(state.selectedJoint);
    }
  }

  async function selectJoint(jointName) {
    state.selectedJoint = jointName;
    state.rowCache.forEach((refs, name) => {
      refs.tr.classList.toggle("selected", name === jointName);
    });
    updateJoggerUI();
    try {
      await apiPost("/api/select_joint", { joint: jointName });
      refreshSimFrameNow();
    } catch (_) {
      // 兼容旧版或瞬态错误
    }
  }

  function updateTopbar(data) {
    const sim = data.sim || {};
    const real = data.real || {};
    const estop = Boolean(sim.estop || real.estop);
    state.estopActive = estop;

    $("sim-dot").className = "brand-dot " + (estop ? "estop" : sim.running ? "online" : "");
    $("sim-status-text").textContent = estop
      ? "Sim 已急停"
      : sim.running
      ? sim.render_available
        ? "Sim 运行中"
        : "Sim 无GL"
      : "Sim 离线";

    if (real.mode === "ssh" && real.connected) {
      $("real-status-text").textContent = `实机 ${real.host}`;
    } else if (real.error) {
      $("real-status-text").textContent = "Mock (实机回退)";
    } else {
      $("real-status-text").textContent = "Mock 模拟";
    }

    const estopBtn = $("btn-estop");
    if (estopBtn) {
      estopBtn.dataset.active = estop ? "true" : "false";
      estopBtn.textContent = estop ? "🔓 解除急停" : "🛑 急停 E-STOP";
    }

    const fallback = $("sim-frame-fallback");
    const img = $("sim-frame-img");
    if (sim.render_available === false) {
      fallback.classList.remove("hidden");
      img.classList.add("hidden");
    } else {
      fallback.classList.add("hidden");
      img.classList.remove("hidden");
    }

    const cam = data.camera || sim.camera;
    if (cam && !state.camDragging && !state.cameraInFlight && !state.cameraDirty) {
      state.camera.azimuth = Number(cam.azimuth ?? state.camera.azimuth);
      state.camera.elevation = Number(cam.elevation ?? state.camera.elevation);
      state.camera.distance = Number(cam.distance ?? state.camera.distance);
      if (Array.isArray(cam.lookat) && cam.lookat.length === 3) {
        state.camera.lookat = cam.lookat.map(Number);
      }
      updateCameraHud();
    }
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function updateCameraHud() {
    const c = state.camera;
    const az = Math.round(c.azimuth);
    const el = Math.round(c.elevation);
    $("hud-cam-vals").textContent = `方位: ${az >= 0 ? "+" : ""}${az}° · 俯仰: ${el >= 0 ? "+" : ""}${el}° · 视距: ${c.distance.toFixed(2)}m`;
  }

  async function flushCameraUpdate() {
    if (state.cameraInFlight) {
      state.cameraDirty = true;
      return;
    }
    state.cameraInFlight = true;
    state.cameraDirty = false;
    try {
      await apiPost("/api/camera", {
        azimuth: Number(state.camera.azimuth.toFixed(2)),
        elevation: Number(state.camera.elevation.toFixed(2)),
        distance: Number(state.camera.distance.toFixed(3)),
        lookat: state.camera.lookat.map((x) => Number(x.toFixed(4))),
      });
      refreshSimFrameNow();
    } catch (_) {
      // 忽略瞬态请求错误，保证拖拽顺畅
    } finally {
      state.cameraInFlight = false;
      if (state.cameraDirty) {
        flushCameraUpdate();
      }
    }
  }

  function updateJointTable(joints) {
    if (!state.tableInitialized) initJointTable(joints);
    joints.forEach((j) => {
      const r = state.rowCache.get(j.name);
      if (!r) return;
      r.tr.classList.toggle("selected", j.name === state.selectedJoint);
      r.sim_q.textContent = fmtRad(j.sim_q, 3);
      r.sim_deg.textContent = fmtDeg(j.sim_q);
      r.real_raw.textContent = fmtRad(j.real_raw_motor, 2);
      r.real_cal.textContent = fmtRad(j.real_cal_q, 3);
      r.real_deg.textContent = fmtDeg(j.real_cal_q);
      r.offset.textContent = fmtRad(j.zero_offset, 3);
      r.signBtn.textContent = j.sign > 0 ? "+1" : "-1";
      r.signBtn.classList.toggle("neg", j.sign < 0);
      r.diff_rad.textContent = fmtRad(j.diff_rad, 3);
      r.diff_deg.textContent = fmtDeg(j.diff_rad);
      const b = consistencyBadge(j.consistency);
      r.badge.textContent = b.text;
      r.badge.className = b.cls;
    });
  }

  function updateJoggerUI() {
    const j = (state.latest?.joints || []).find((x) => x.name === state.selectedJoint);
    if (!j) return;

    const isRealOnly = state.jogTarget === "real";
    const sliderMin = isRealOnly ? Math.min(-6.28, Number((j.real_cal_q - 3.14).toFixed(2))) : j.range[0];
    const sliderMax = isRealOnly ? Math.max(6.28, Number((j.real_cal_q + 3.14).toFixed(2))) : j.range[1];

    $("jog-joint-name").textContent = `${j.name_zh} (${j.name})`;
    $("viewport-highlight-badge").textContent = `高亮: ${j.name_zh} (${j.name})`;
    $("jog-joint-meta").textContent = isRealOnly
      ? `${j.port} | ID:${j.motor_id} | 找零范围 [${sliderMin.toFixed(2)}, ${sliderMax.toFixed(2)}]`
      : `${j.port} | ID:${j.motor_id} | [${j.range[0].toFixed(2)}, ${j.range[1].toFixed(2)}]`;
    $("jog-sim-q").textContent = `${fmtRad(j.sim_q, 3)} (${fmtDeg(j.sim_q)})`;
    $("jog-real-q").textContent = `${fmtRad(j.real_cal_q, 3)} (${fmtDeg(j.real_cal_q)})`;

    const slider = $("jog-angle-slider");
    slider.min = sliderMin;
    slider.max = sliderMax;
    $("jog-min-label").textContent = sliderMin.toFixed(2);
    $("jog-max-label").textContent = sliderMax.toFixed(2);

    if (!state.sliderDragging && !state.jogInFlight && Date.now() > state.sliderHoldUntil) {
      const refVal = isRealOnly ? j.real_cal_q : j.sim_target;
      slider.value = refVal;
      $("jog-slider-val").textContent = `${fmtRad(refVal, 3)} (${fmtDeg(refVal)})`;
    }
  }

  function updateIMU(data) {
    const simImu = data.sim?.imu || {};
    const realImu = data.real?.imu || {};
    const simRpy = simImu.rpy || [0, 0, 0];
    const rawRpy = realImu.raw_rpy || [0, 0, 0];
    const calRpy = realImu.cal_rpy || [0, 0, 0];
    const off = realImu.offsets || { roll: 0, pitch: 0, yaw: 0 };
    const signs = realImu.signs || { roll: 1, pitch: 1, yaw: 1 };

    const mirrorOn = Boolean(data.sim?.mirror_real_imu);
    state.imuMirror = mirrorOn;
    const mirrorBtn = $("btn-imu-mirror");
    if (mirrorBtn) {
      mirrorBtn.dataset.enabled = mirrorOn ? "true" : "false";
      mirrorBtn.textContent = mirrorOn ? "🪞 镜像中：晃动真机观察3D" : "🪞 3D 实时镜像真机姿态";
    }

    $("imu-mini-summary").textContent = `Real RPY: ${fmtDeg(calRpy[0])} / ${fmtDeg(calRpy[1])} / ${fmtDeg(calRpy[2])}`;

    ["roll", "pitch", "yaw"].forEach((ax, i) => {
      $(`imu-sim-${ax}`).textContent = `${fmtRad(simRpy[i], 3)} (${fmtDeg(simRpy[i])})`;
      $(`imu-raw-${ax}`).textContent = fmtRad(rawRpy[i], 3);
      $(`imu-cal-${ax}`).textContent = `${fmtRad(calRpy[i], 3)} (${fmtDeg(calRpy[i])})`;
      $(`imu-diff-${ax}`).textContent = fmtRad(simRpy[i] - calRpy[i], 4);
      $(`imu-off-${ax}`).textContent = fmtRad(off[ax] || 0, 4);
      const sBtn = $(`imu-sign-${ax}`);
      if (sBtn) {
        const sVal = Number(signs[ax] ?? 1);
        sBtn.textContent = sVal > 0 ? "+1" : "-1";
        sBtn.classList.toggle("neg", sVal < 0);
      }
    });

    const fmtVec = (v) => `[${(v || [0, 0, 0]).map((x) => Number(x).toFixed(3)).join(", ")}]`;
    $("imu-sim-gyro").textContent = fmtVec(simImu.gyro);
    $("imu-real-gyro").textContent = fmtVec(realImu.gyro);
    $("imu-sim-accel").textContent = fmtVec(simImu.accel);
    $("imu-real-accel").textContent = fmtVec(realImu.accel);
  }

  function updateDirectionVerifyBox(jointName, beforeSim, beforeReal, res) {
    const box = $("dir-verify-box");
    const badge = $("dir-verify-badge");
    const msg = $("dir-verify-msg");
    const deltas = $("dir-verify-deltas");

    const dSim = res.sim_q - beforeSim;
    const dReal = res.real_cal_q - beforeReal;
    deltas.textContent = `ΔSim: ${fmtRad(dSim, 4)} | ΔReal: ${fmtRad(dReal, 4)}`;

    if (res.target === "real") {
      box.className = "dir-verify-box";
      badge.className = "badge badge-warn";
      badge.textContent = "找零模式";
      msg.textContent = "找零模式：可用正反转将实物调至与右图 Sim 姿态一致（或急停手掰），再点左侧【对齐】，最后切【Sim+Real 同步】测方向";
      return;
    }

    if (res.target !== "sync") {
      box.className = "dir-verify-box";
      badge.className = "badge badge-neutral";
      badge.textContent = "仅 Sim";
      msg.textContent = "切换“Sim+Real 同步”可自动核验方向";
      return;
    }

    if (res.direction_match === true) {
      box.className = "dir-verify-box match";
      badge.className = "badge badge-ok";
      badge.textContent = "同向 ✅";
      msg.textContent = `${jointName} 方向一致，运动正常`;
    } else if (res.direction_match === false) {
      box.className = "dir-verify-box mismatch";
      badge.className = "badge badge-err";
      badge.textContent = "反向 ⚠️";
      msg.textContent = `${jointName} Sim/Real 反向，请点左侧【方向】切换 +1/-1`;
    } else {
      box.className = "dir-verify-box";
      badge.className = "badge badge-neutral";
      badge.textContent = "位移小";
      msg.textContent = "位移过小或到达限位，请增大步进再试";
    }
  }

  async function calibrateJoint(jointName, payload) {
    try {
      await apiPost("/api/calibrate", { joint: jointName, ...payload });
      showToast(`已更新 ${jointName} 标定`, "success");
      await pollState();
    } catch (err) {
      showToast(`标定失败: ${err.message}`, "error");
    }
  }

  async function jogJoint(payload) {
    const j = (state.latest?.joints || []).find((x) => x.name === state.selectedJoint);
    if (!j) return;
    if (state.estopActive) {
      showToast("当前处于急停 (E-STOP) 状态，请先点击右上角【解除急停】后再点动！", "error");
      return;
    }
    const beforeSim = j.sim_q;
    const beforeReal = j.real_cal_q;
    state.jogInFlight = true;
    state.sliderHoldUntil = Date.now() + 1000;
    try {
      const res = await apiPost("/api/jog", {
        joint: j.name,
        target: state.jogTarget,
        ...payload,
      });
      updateDirectionVerifyBox(j.name, beforeSim, beforeReal, res);
      await pollState();
      refreshSimFrameNow();
    } catch (err) {
      showToast(`点动失败: ${err.message}`, "error");
    } finally {
      state.jogInFlight = false;
    }
  }

  function scheduleNextState() {
    if (state.stateTimer) clearTimeout(state.stateTimer);
    const delay = state.stateFailCount >= 2 ? BACKOFF_MS : STATE_POLL_MS;
    state.stateTimer = setTimeout(pollState, delay);
  }

  async function pollState() {
    if (state.stateInFlight || state.reloading) return;
    state.stateInFlight = true;
    try {
      const data = await apiGet("/api/state");
      if (data.server_boot_id) {
        if (state.serverBootId === null) {
          state.serverBootId = data.server_boot_id;
        } else if (data.server_boot_id !== state.serverBootId) {
          state.reloading = true;
          showToast("后台代码已热更新，正在自动刷新页面...", "info");
          setTimeout(() => window.location.reload(), 300);
          return;
        }
      }
      state.stateFailCount = 0;
      state.latest = data;
      updateTopbar(data);
      updateJointTable(data.joints || []);
      updateJoggerUI();
      updateIMU(data);
      updateDeployUI(data);
    } catch (_) {
      state.stateFailCount += 1;
      $("sim-status-text").textContent = "与本地后台断开";
      $("sim-dot").className = "brand-dot";
    } finally {
      state.stateInFlight = false;
      scheduleNextState();
    }
  }

  function updateDeployUI(data) {
    const dep = data.deploy;
    if (!dep) return;
    state.deploy.running = Boolean(dep.running);

    const imuSafe = Boolean(dep.imu_safe);
    const gateBadge = $("dep-imu-gate-badge");
    gateBadge.className = imuSafe ? "badge badge-ok" : "badge badge-err";
    gateBadge.textContent = imuSafe ? "安全 ✓" : "超限拦截 ⚠";
    const imuTilt = Number(dep.imu_tilt_deg ?? 0).toFixed(1) + "°";
    $("dep-imu-tilt").textContent = imuTilt;
    $("dep-real-tilt-2").textContent = imuTilt;

    const real = data.real || {};
    const piBadge = $("dep-pi-badge");
    if (real.mode === "ssh" && real.connected) {
      piBadge.className = "badge badge-ok";
      piBadge.textContent = "实机已连";
      $("dep-pi-host").textContent = real.host || "-";
    } else {
      piBadge.className = "badge badge-neutral";
      piBadge.textContent = "Mock";
      $("dep-pi-host").textContent = "离线模拟";
    }

    const runBadge = $("dep-run-badge");
    runBadge.className = dep.running ? "badge badge-ok" : "badge badge-neutral";
    runBadge.textContent = dep.running ? (dep.dry_run ? "只读巡检" : "闭环运行中") : "待机";
    $("dep-mode-txt").textContent = dep.running ? `${dep.target}/${dep.mode}` : "-";

    const pct = Math.round(clamp(Number(dep.soft_start_alpha ?? 0), 0, 1) * 100);
    $("dep-soft-bar").style.width = `${pct}%`;
    $("dep-soft-pct").textContent = `${pct}%`;

    const simTilt = Number(dep.sim_tilt_deg ?? 0).toFixed(1) + "°";
    $("dep-sim-tilt").textContent = simTilt;
    $("dep-cmd-echo").textContent = `${dep.mode || state.deploy.mode} | H=${Number(dep.height ?? state.deploy.height).toFixed(2)} | Vx=${Number(dep.vx ?? state.deploy.vx).toFixed(2)}`;

    const errBar = $("dep-error-bar");
    if (dep.last_error) {
      errBar.className = "dep-error-bar err";
      errBar.textContent = `拦截 / 异常: ${dep.last_error}`;
    } else if (dep.running) {
      errBar.className = "dep-error-bar ok";
      errBar.textContent = `闭环运行中 (${dep.target} · ${dep.mode})，可实时拖动高度与速度滑块。`;
    } else {
      errBar.className = "dep-error-bar";
      errBar.textContent = imuSafe
        ? "就绪：IMU 倾角安全 (<15°)，可选择目标启动闭环控制。"
        : "警告：Real IMU 倾角 >= 15°，请先在【初始标定 -> IMU 姿态校准】归零后再启动真机闭环！";
    }

    // 右下监控卡片同步
    $("dr-status").textContent = dep.running ? (dep.dry_run ? "巡检中" : "运行中") : "待机";
    $("dr-mode").textContent = dep.mode || state.deploy.mode;
    $("dr-sim-tilt").textContent = simTilt;
    $("dr-imu-tilt").textContent = imuTilt;
    $("dr-alpha").textContent = `${pct}%`;
    $("dr-cmd").textContent = `H=${Number(dep.height ?? state.deploy.height).toFixed(2)} Vx=${Number(dep.vx ?? state.deploy.vx).toFixed(2)}`;
  }

  async function sendDeployCommand() {
    if (!state.deploy.running) return;
    try {
      await apiPost("/api/deploy/command", {
        mode: state.deploy.mode,
        height: state.deploy.height,
        vx: state.deploy.vx,
        vyaw: state.deploy.vyaw,
      });
    } catch (_) {}
  }

  function switchPage(page) {
    state.activePage = page;
    $("page-switcher").querySelectorAll(".page-btn").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
    $("calib-left-content").classList.toggle("active", page === "calib");
    $("deploy-left-content").classList.toggle("active", page === "deploy");
    $("jogger-card").classList.toggle("hidden", page !== "calib");
    $("deploy-right-card").classList.toggle("hidden", page !== "deploy");
  }

  function bindEvents() {
    $("page-switcher").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".page-btn");
      if (!btn) return;
      switchPage(btn.dataset.page);
    });
    // 左侧标签页切换
    $("left-tabs").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".tab-btn");
      if (!btn) return;
      const tab = btn.dataset.tab;
      $("left-tabs").querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("panel-joints").classList.toggle("active", tab === "joints");
      $("panel-imu").classList.toggle("active", tab === "imu");
    });

    // 视角预设切换
    $("camera-presets").addEventListener("click", async (ev) => {
      const btn = ev.target.closest(".seg-btn");
      if (!btn) return;
      const preset = btn.dataset.preset;
      state.cameraPreset = preset;
      $("camera-presets").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      try {
        const res = await apiPost("/api/camera", { preset });
        if (res.camera) {
          state.camera = {
            azimuth: Number(res.camera.azimuth),
            elevation: Number(res.camera.elevation),
            distance: Number(res.camera.distance),
            lookat: Array.isArray(res.camera.lookat) ? res.camera.lookat.map(Number) : [0, 0, 0.25],
          };
          updateCameraHud();
        }
        refreshSimFrameNow();
      } catch (err) {
        showToast(`视角切换失败: ${err.message}`, "error");
      }
    });

    // 3D 视口鼠标自由交互：左键旋转、滚轮缩放、右键/Shift+左键平移、双击复位
    const viewport = $("sim-viewport");
    viewport.addEventListener("contextmenu", (ev) => ev.preventDefault());

    viewport.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0 && ev.button !== 2) return;
      ev.preventDefault();
      state.camDragging = true;
      state.camDragMode = ev.button === 2 || ev.shiftKey ? "pan" : "rotate";
      state.camLastX = ev.clientX;
      state.camLastY = ev.clientY;
      viewport.classList.add("dragging");
      try { viewport.setPointerCapture(ev.pointerId); } catch (_) {}
    });

    viewport.addEventListener("pointermove", (ev) => {
      if (!state.camDragging) return;
      const dx = ev.clientX - state.camLastX;
      const dy = ev.clientY - state.camLastY;
      state.camLastX = ev.clientX;
      state.camLastY = ev.clientY;
      if (dx === 0 && dy === 0) return;

      $("camera-presets").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));

      if (state.camDragMode === "pan") {
        const panScale = state.camera.distance * 0.0018;
        const azRad = (state.camera.azimuth * Math.PI) / 180;
        const rightX = Math.sin(azRad);
        const rightY = -Math.cos(azRad);
        state.camera.lookat[0] = clamp(state.camera.lookat[0] - dx * rightX * panScale, -1.5, 1.5);
        state.camera.lookat[1] = clamp(state.camera.lookat[1] - dx * rightY * panScale, -1.5, 1.5);
        state.camera.lookat[2] = clamp(state.camera.lookat[2] + dy * panScale, -0.5, 1.5);
      } else {
        state.camera.azimuth = ((state.camera.azimuth - dx * 0.45 + 180) % 360 + 360) % 360 - 180;
        state.camera.elevation = clamp(state.camera.elevation - dy * 0.35, -85, 85);
      }
      updateCameraHud();
      flushCameraUpdate();
    });

    const endDrag = (ev) => {
      if (!state.camDragging) return;
      state.camDragging = false;
      state.camDragMode = null;
      viewport.classList.remove("dragging");
      try { viewport.releasePointerCapture(ev.pointerId); } catch (_) {}
      flushCameraUpdate();
    };
    viewport.addEventListener("pointerup", endDrag);
    viewport.addEventListener("pointercancel", endDrag);

    viewport.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const factor = 1 + clamp(ev.deltaY, -120, 120) * 0.0012;
        state.camera.distance = clamp(state.camera.distance * factor, 0.45, 3.0);
        updateCameraHud();
        flushCameraUpdate();
      },
      { passive: false }
    );

    viewport.addEventListener("dblclick", async () => {
      state.cameraPreset = "iso";
      $("camera-presets").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === "iso"));
      try {
        const res = await apiPost("/api/camera", { preset: "iso" });
        if (res.camera) {
          state.camera = {
            azimuth: Number(res.camera.azimuth),
            elevation: Number(res.camera.elevation),
            distance: Number(res.camera.distance),
            lookat: Array.isArray(res.camera.lookat) ? res.camera.lookat.map(Number) : [0, 0, 0.25],
          };
          updateCameraHud();
        }
        refreshSimFrameNow();
      } catch (_) {}
    });

    if ($("btn-estop")) {
      $("btn-estop").addEventListener("click", async () => {
        try {
          const res = await apiPost("/api/estop", { active: !state.estopActive });
          showToast(res.estop ? "已触发紧急急停！" : "已解除急停", res.estop ? "error" : "success");
          await pollState();
        } catch (err) {
          showToast(`急停失败: ${err.message}`, "error");
        }
      });
    }

    $("btn-save-config").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/save_config", {});
        showToast(`已保存至 ${res.path}`, "success");
      } catch (err) {
        showToast(`保存失败: ${err.message}`, "error");
      }
    });

    $("btn-load-config").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/load_config", {});
        showToast(`已加载 ${res.path}`, "success");
        await pollState();
      } catch (err) {
        showToast(`加载失败: ${err.message}`, "error");
      }
    });

    async function connectPi(modeOverride = null) {
      if (modeOverride) {
        $("pi-mode-select").value = modeOverride;
        if (!$("pi-host-input").value.trim()) $("pi-host-input").value = "raspberrypi.local";
        if (!$("pi-user-input").value.trim()) $("pi-user-input").value = "pi";
        if (!$("pi-pass-input").value) $("pi-pass-input").value = "pi";
      }
      const mode = $("pi-mode-select").value;
      const host = $("pi-host-input").value.trim();
      const user = $("pi-user-input").value.trim() || "pi";
      const password = $("pi-pass-input").value;
      try {
        const res = await apiPost("/api/connect_pi", { mode, host, user, password });
        if (res.mode === "ssh" && res.connected) {
          showToast(`已连接树莓派 ${host}`, "success");
        } else if (mode === "ssh" && !res.connected) {
          showToast(`连接失败，已回退 Mock: ${res.error || ""}`, "error");
        } else {
          showToast("已切换 Mock 模拟", "info");
        }
        await pollState();
      } catch (err) {
        showToast(`连接失败: ${err.message}`, "error");
      }
    }

    $("btn-connect-pi").addEventListener("click", () => connectPi(null));
    if ($("btn-quick-connect-pi")) {
      $("btn-quick-connect-pi").addEventListener("click", () => connectPi("ssh"));
    }

    $("btn-reset-mock").addEventListener("click", async () => {
      try {
        await apiPost("/api/connect_pi", { mode: "mock", reset_mock: true });
        $("pi-mode-select").value = "mock";
        showToast("已重置 Mock 偏差", "info");
        await pollState();
      } catch (err) {
        showToast(`重置失败: ${err.message}`, "error");
      }
    });

    $("target-segmented").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".seg-btn");
      if (!btn) return;
      state.jogTarget = btn.dataset.target;
      $("target-segmented").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateJoggerUI();
      const box = $("dir-verify-box");
      const badge = $("dir-verify-badge");
      const msg = $("dir-verify-msg");
      if (state.jogTarget === "real") {
        box.className = "dir-verify-box";
        badge.className = "badge badge-warn";
        badge.textContent = "找零模式";
        msg.textContent = "找零模式：可用正反转将实物调至与右图 Sim 姿态一致（或急停手掰），再点左侧【对齐】，最后切【Sim+Real 同步】测方向";
      } else if (state.jogTarget === "sim") {
        box.className = "dir-verify-box";
        badge.className = "badge badge-neutral";
        badge.textContent = "仅 Sim";
        msg.textContent = "切换“Sim+Real 同步”可自动核验方向";
      } else {
        box.className = "dir-verify-box";
        badge.className = "badge badge-neutral";
        badge.textContent = "待测试";
        msg.textContent = "点击【正转】或【反转】核验 Sim 与 Real 是否同向";
      }
    });

    $("step-segmented").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".seg-btn");
      if (!btn) return;
      state.stepRad = parseFloat(btn.dataset.step);
      $("step-segmented").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });

    $("btn-jog-rev").addEventListener("click", () => jogJoint({ delta_rad: -state.stepRad }));
    $("btn-jog-fwd").addEventListener("click", () => jogJoint({ delta_rad: state.stepRad }));
    $("btn-jog-nominal").addEventListener("click", () => jogJoint({ action: "nominal" }));
    $("btn-jog-zero").addEventListener("click", () => jogJoint({ action: "zero" }));

    const angleSlider = $("jog-angle-slider");
    const beginSliderDrag = () => {
      state.sliderDragging = true;
      state.sliderHoldUntil = Date.now() + 1500;
    };
    angleSlider.addEventListener("pointerdown", beginSliderDrag);
    angleSlider.addEventListener("mousedown", beginSliderDrag);
    angleSlider.addEventListener("touchstart", beginSliderDrag);
    angleSlider.addEventListener("input", () => {
      state.sliderDragging = true;
      state.sliderHoldUntil = Date.now() + 1500;
      const v = parseFloat(angleSlider.value);
      $("jog-slider-val").textContent = `${fmtRad(v, 3)} (${fmtDeg(v)})`;
    });
    angleSlider.addEventListener("change", () => {
      state.sliderDragging = false;
      state.sliderHoldUntil = Date.now() + 1200;
      jogJoint({ target_rad: parseFloat(angleSlider.value) });
    });
    angleSlider.addEventListener("pointerup", () => { state.sliderDragging = false; });
    angleSlider.addEventListener("pointercancel", () => { state.sliderDragging = false; });

    $("btn-imu-mirror").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/imu_mirror", { enabled: !state.imuMirror });
        state.imuMirror = Boolean(res.mirror_real_imu);
        showToast(
          state.imuMirror ? "已开启 3D 实时镜像：轻歪真机即可观察 Sim 同步倾斜" : "已关闭 3D 实时镜像",
          state.imuMirror ? "success" : "info"
        );
        await pollState();
        refreshSimFrameNow();
      } catch (err) {
        showToast(`切换 3D 镜像失败: ${err.message}`, "error");
      }
    });

    document.querySelectorAll(".imu-sign").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const axis = btn.dataset.axis;
        const curSign = Number(state.latest?.real?.imu?.signs?.[axis] ?? 1);
        const nextSign = curSign > 0 ? -1 : 1;
        try {
          await apiPost("/api/calibrate", { imu_signs: { [axis]: nextSign } });
          showToast(`IMU ${axis.toUpperCase()} 方向已切换为 ${nextSign > 0 ? "+1" : "-1"}`, "success");
          await pollState();
          refreshSimFrameNow();
        } catch (err) {
          showToast(`切换 IMU 方向失败: ${err.message}`, "error");
        }
      });
    });

    $("btn-align-all-joints")?.addEventListener("click", async () => {
      if (!confirm("请确认机器人已在吊架上摆好标准微屈站姿（与右侧 3D 模型完全一致）。是否将全部 11 关节一键对齐到 Sim？")) return;
      try {
        const res = await apiPost("/api/calibrate", { action: "align_all_to_sim" });
        showToast(res.message || "已完成全部 11 关节一键对齐", "success");
        await pollState();
      } catch (err) {
        showToast(`全关节对齐失败: ${err.message}`, "error");
      }
    });

    $("btn-auto-unwrap-revolutions")?.addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/calibrate", { action: "auto_unwrap" });
        showToast(res.message || "整圈吸附完成", "info");
        await pollState();
      } catch (err) {
        showToast(`整圈吸附失败: ${err.message}`, "error");
      }
    });

    $("btn-imu-zero").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/calibrate", { action: "zero_imu" });
        const off = res.imu_offsets || {};
        showToast(`IMU 已归零 (R=${fmtRad(off.roll || 0, 3)}, P=${fmtRad(off.pitch || 0, 3)})`, "success");
        await pollState();
      } catch (err) {
        showToast(`IMU 归零失败: ${err.message}`, "error");
      }
    });

    $("btn-imu-align").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/calibrate", { action: "align_imu_to_sim" });
        const off = res.imu_offsets || {};
        showToast(`IMU 已对齐 Sim (R=${fmtRad(off.roll || 0, 3)}, P=${fmtRad(off.pitch || 0, 3)})`, "success");
        await pollState();
      } catch (err) {
        showToast(`IMU 对齐失败: ${err.message}`, "error");
      }
    });

    document.querySelectorAll(".imu-delta").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const axis = btn.dataset.axis;
        const delta = parseFloat(btn.dataset.delta);
        const curOff = state.latest?.real?.imu?.offsets?.[axis] || 0;
        const nextOff = Number((curOff + delta).toFixed(6));
        try {
          await apiPost("/api/calibrate", { imu_offsets: { [axis]: nextOff } });
          showToast(`IMU ${axis.toUpperCase()} 偏置: ${fmtRad(nextOff, 4)}`, "success");
          await pollState();
        } catch (err) {
          showToast(`IMU 微调失败: ${err.message}`, "error");
        }
      });
    });
    $("chk-auto-frame").addEventListener("change", () => {
      if ($("chk-auto-frame").checked) {
        refreshSimFrameNow();
      } else if (state.frameTimer) {
        clearTimeout(state.frameTimer);
        state.frameTimer = null;
      }
    });

    // 闭环调试控制绑定
    $("deploy-target-seg").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".seg-btn");
      if (!btn) return;
      state.deploy.target = btn.dataset.target;
      state.deploy.dry_run = btn.dataset.dry === "true";
      $("deploy-target-seg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });

    let autoSquatTimer = null;
    let autoSquatT0 = 0;

    function syncAutoSquatBox() {
      const box = $("squat-auto-box");
      if (box) box.classList.toggle("hidden", state.deploy.mode !== "squat");
      if (state.deploy.mode !== "squat" && $("chk-auto-squat")) {
        $("chk-auto-squat").checked = false;
        stopAutoSquatLoop();
      }
    }

    function stopAutoSquatLoop() {
      if (autoSquatTimer) {
        clearInterval(autoSquatTimer);
        autoSquatTimer = null;
      }
    }

    function startAutoSquatLoop() {
      stopAutoSquatLoop();
      if (!$("chk-auto-squat") || !$("chk-auto-squat").checked || state.deploy.mode !== "squat") return;
      autoSquatT0 = performance.now();
      autoSquatTimer = setInterval(() => {
        if (!$("chk-auto-squat")?.checked || state.deploy.mode !== "squat") {
          stopAutoSquatLoop();
          return;
        }
        const period = Math.max(2.5, parseFloat($("dep-squat-period")?.value || "5.0"));
        const elapsedSec = (performance.now() - autoSquatT0) / 1000.0;
        const h = 0.417 + 0.037 * Math.cos((2.0 * Math.PI * elapsedSec) / period);
        state.deploy.height = Number(h.toFixed(3));
        $("dep-h-slider").value = state.deploy.height.toFixed(3);
        $("dep-h-val").textContent = `${state.deploy.height.toFixed(3)} m`;
        sendDeployCommand();
      }, 100);
    }

    $("deploy-mode-seg").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".seg-btn");
      if (!btn) return;
      state.deploy.mode = btn.dataset.mode;
      $("deploy-mode-seg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      syncAutoSquatBox();
      sendDeployCommand();
    });

    if ($("chk-auto-squat")) {
      $("chk-auto-squat").addEventListener("change", () => {
        if ($("chk-auto-squat").checked) startAutoSquatLoop();
        else stopAutoSquatLoop();
      });
    }
    if ($("dep-squat-period")) {
      $("dep-squat-period").addEventListener("input", () => {
        const p = parseFloat($("dep-squat-period").value || "5.0");
        $("dep-squat-period-val").textContent = `${p.toFixed(1)} s`;
      });
    }

    $("dep-h-slider").addEventListener("input", (ev) => {
      state.deploy.height = parseFloat(ev.target.value);
      $("dep-h-val").textContent = `${state.deploy.height.toFixed(3)} m`;
      sendDeployCommand();
    });

    $("dep-vx-slider").addEventListener("input", (ev) => {
      state.deploy.vx = parseFloat(ev.target.value);
      $("dep-vx-val").textContent = `${fmtRad(state.deploy.vx, 2)} m/s`;
      sendDeployCommand();
    });

    $("dep-vyaw-slider").addEventListener("input", (ev) => {
      state.deploy.vyaw = parseFloat(ev.target.value);
      $("dep-vyaw-val").textContent = `${fmtRad(state.deploy.vyaw, 2)} rad/s`;
      sendDeployCommand();
    });

    $("btn-deploy-start").addEventListener("click", async () => {
      try {
        await apiPost("/api/deploy/start", {
          target: state.deploy.target,
          mode: state.deploy.mode,
          dry_run: state.deploy.dry_run,
          height: state.deploy.height,
          vx: state.deploy.vx,
          vyaw: state.deploy.vyaw,
        });
        showToast(`已启动闭环控制 (${state.deploy.target} · ${state.deploy.mode})`, "success");
        await pollState();
        refreshSimFrameNow();
      } catch (err) {
        showToast(`启动失败: ${err.message}`, "error");
        await pollState();
      }
    });

    $("btn-deploy-stop").addEventListener("click", async () => {
      stopAutoSquatLoop();
      if ($("chk-auto-squat")) $("chk-auto-squat").checked = false;
      try {
        await apiPost("/api/deploy/stop", {});
        showToast("已安全停机 (BRAKE) 并恢复悬空台架", "info");
        await pollState();
        refreshSimFrameNow();
      } catch (err) {
        showToast(`停机失败: ${err.message}`, "error");
      }
    });

    const btnResetStand = $("btn-reset-stand");
    if (btnResetStand) {
      btnResetStand.addEventListener("click", async () => {
        try {
          btnResetStand.disabled = true;
          const res = await apiPost("/api/reset_stand", { kp: 2.0, kd: 0.12 });
          showToast(res.message || "已平滑复位至默认站立姿态", "success");
          await pollState();
          refreshSimFrameNow();
        } catch (err) {
          showToast(`复位失败: ${err.message}`, "error");
        } finally {
          btnResetStand.disabled = false;
        }
      });
    }

    $("btn-deploy-push").addEventListener("click", async () => {
      try {
        await apiPost("/api/deploy/push", { force: 10.0 });
        showToast("已向 Sim 施加 10N 侧向脉冲冲击", "info");
        refreshSimFrameNow();
      } catch (err) {
        showToast(`抗扰冲击失败: ${err.message}`, "error");
      }
    });

    $("btn-deploy-sync-pi").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/deploy/sync_pi", {});
        showToast(res.message || "已将标定与控制脚本同步至树莓派", "success");
      } catch (err) {
        showToast(`同步失败: ${err.message}`, "error");
      }
    });

    $("btn-dep-zero-vel").addEventListener("click", () => {
      state.deploy.vx = 0.0;
      state.deploy.vyaw = 0.0;
      $("dep-vx-slider").value = "0";
      $("dep-vyaw-slider").value = "0";
      $("dep-vx-val").textContent = "+0.00 m/s";
      $("dep-vyaw-val").textContent = "+0.00 rad/s";
      sendDeployCommand();
    });

    $("btn-dep-std-h").addEventListener("click", () => {
      state.deploy.height = 0.454;
      $("dep-h-slider").value = "0.454";
      $("dep-h-val").textContent = "0.454 m";
      sendDeployCommand();
    });
  }

  bindEvents();
  pollState();
  refreshSimFrameNow();
})();

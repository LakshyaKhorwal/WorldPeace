/* WorldPeace thin client.
 *
 * The host server is authoritative: it validates every rule, computes the
 * per-player Fog-of-War view and pushes it over a WebSocket. This client only
 * renders the latest view and turns clicks / key presses into requests.
 * The single exception is the "in your range" tile shading, a display hint
 * that the host re-checks on every action.
 */
(function () {
  "use strict";

  var STORAGE_KEY = "worldpeace.session";
  var ACTION_LABELS = { move: "Move", attack: "Attack", give_ap: "Give AP", extend_range: "Extend Range" };

  var state = {
    gameId: null,
    playerId: null,
    token: null,
    view: null,
    seq: -1,
    mode: null,
    ws: null,
    wsRetry: 0,
    wsTimer: null,
    gridSize: 0,
    focus: { x: 0, y: 0 },
    cells: [],
    configDirty: false,
    seenNotices: {},
    countries: [],
    zoom: 1,          // 1 = fit the whole board in the window
    menu: null,       // {x, y} of the tile whose menu is open
    menuSig: "",
  };

  // Tile size limits (px). Big boards shrink toward MIN_CELL, small boards
  // grow only up to MAX_CELL so a 5x5 board does not become huge.
  var MIN_CELL = 6;
  var MAX_CELL = 72;

  function $(id) { return document.getElementById(id); }

  // ---------------------------------------------------------------- utils
  function announce(message, isError) {
    var el = $("announcer");
    el.classList.toggle("error", Boolean(isError));
    el.classList.remove("faded");
    el.textContent = message;
    // In game the message is a toast over the board: fade it out after a few
    // seconds (the text stays in the live region for assistive tech).
    window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(function () { el.classList.add("faded"); }, isError ? 9000 : 5000);
  }

  function saveSession() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
        gameId: state.gameId, playerId: state.playerId, token: state.token,
      }));
    } catch (e) { /* storage unavailable: session lasts for this page only */ }
  }

  function loadSession() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (e) { return null; }
  }

  function clearSession() {
    try { window.localStorage.removeItem(STORAGE_KEY); } catch (e) { /* ignore */ }
  }

  function api(method, path, body) {
    var headers = { "Accept": "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (state.token) headers["X-Player-Token"] = state.token;
    return fetch(path, {
      method: method,
      headers: headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    }).then(function (resp) {
      return resp.text().then(function (text) {
        var data = null;
        try { data = text ? JSON.parse(text) : null; } catch (e) { data = null; }
        if (!resp.ok) {
          var err = new Error(describeError(data, resp.status));
          err.status = resp.status;
          err.code = data && data.code;
          throw err;
        }
        return data;
      });
    });
  }

  function describeError(data, status) {
    if (data && typeof data === "object") {
      var detail = data.detail;
      if (Array.isArray(detail)) {
        detail = detail.map(function (d) { return d && d.msg ? d.msg : String(d); }).join("; ");
      }
      if (data.code) return "Rejected by host (" + data.code + "): " + (detail || "request refused");
      if (detail) return "Error: " + detail;
    }
    return "Error: request failed with status " + status;
  }

  function fail(err) {
    announce(err && err.message ? err.message : "Error: request failed", true);
  }

  function describeMinutes(total) {
    var h = Math.floor(total / 60), m = total % 60, parts = [];
    if (h) parts.push(h + (h === 1 ? " hour" : " hours"));
    if (m) parts.push(m + (m === 1 ? " minute" : " minutes"));
    return parts.join(" ") || "0 minutes";
  }

  function intOrUndefined(value) {
    if (value === "" || value === null || value === undefined) return undefined;
    var n = Number(value);
    return Number.isFinite(n) ? Math.trunc(n) : undefined;
  }

  function findPlayer(id) {
    var players = (state.view && state.view.players) || [];
    for (var i = 0; i < players.length; i++) if (players[i].player_id === id) return players[i];
    return null;
  }

  function playerLabel(p) {
    return p.name + " (" + (p.country_name || p.country_code) + ")";
  }

  function initials(name) {
    var parts = String(name).trim().split(/\s+/);
    var s = parts.length > 1 ? parts[0][0] + parts[1][0] : String(name).slice(0, 3);
    return s.toUpperCase();
  }

  // ------------------------------------------------------------ countries
  function loadCountries() {
    return api("GET", "/api/countries").then(function (data) {
      state.countries = (data && data.countries) || [];
      ["create-country", "join-country"].forEach(function (id) {
        var select = $(id);
        state.countries.forEach(function (c) {
          var opt = document.createElement("option");
          opt.value = c.code;
          opt.textContent = (c.flag ? c.flag + " " : "") + c.name + " (" + c.code + ")";
          select.appendChild(opt);
        });
      });
    }).catch(fail);
  }

  // ---------------------------------------------------------------- lobby
  function onCreate(event) {
    event.preventDefault();
    var body = {
      host_name: $("create-name").value.trim(),
      host_country: $("create-country").value,
    };
    if (!body.host_name || !body.host_country) {
      announce("Error: enter your name and choose a country avatar.", true);
      return;
    }
    var email = $("create-email").value.trim();
    if (email) body.host_email = email;
    var maxPlayers = intOrUndefined($("create-max").value);
    if (maxPlayers !== undefined) body.max_players = maxPlayers;
    var sp = intOrUndefined($("create-start-points").value);
    if (sp !== undefined) body.starting_points = sp;
    if ($("create-time").value) body.session_time_utc = $("create-time").value;
    var cd = intOrUndefined($("create-cooldown").value);
    if (cd !== undefined) body.session_cooldown_minutes = cd;
    var bs = intOrUndefined($("create-board").value);
    if (bs !== undefined) body.board_size = bs;
    api("POST", "/api/games", body).then(function (data) {
      enterGame(data.game_id, data.host_id, data.host_token, data.state);
      announce("Game " + data.game_id + " created. Share the game ID so players can ask to join.");
    }).catch(fail);
  }

  function onJoin(event) {
    event.preventDefault();
    var gameId = $("join-game-id").value.trim();
    var body = { player_name: $("join-name").value.trim(), country_code: $("join-country").value };
    if (!gameId || !body.player_name || !body.country_code) {
      announce("Error: enter the game ID, your name and choose a country avatar.", true);
      return;
    }
    var email = $("join-email").value.trim();
    if (email) body.email = email;
    api("POST", "/api/games/" + encodeURIComponent(gameId) + "/join", body).then(function (data) {
      enterGame(gameId, data.player_id, data.player_token, null);
      announce("Join request sent to game " + gameId + ". Waiting for the host to approve you.");
    }).catch(fail);
  }

  function enterGame(gameId, playerId, token, initialView) {
    state.gameId = gameId;
    state.playerId = playerId;
    state.token = token;
    state.seq = -1;
    state.view = null;
    saveSession();
    $("create-section").hidden = true;
    $("join-section").hidden = true;
    $("game-info").hidden = false;
    $("game-id-text").textContent = gameId;
    $("game-id-share").textContent = gameId;
    if (initialView) applyView(initialView);
    else refresh();
    connectSocket();
    $("game-info-heading").focus();
  }

  function leaveGame() {
    if (state.ws) { try { state.ws.close(1000); } catch (e) { /* ignore */ } }
    state.ws = null;
    window.clearTimeout(state.wsTimer);
    clearSession();
    window.location.reload();
  }

  function refresh() {
    return api("GET", "/api/games/" + encodeURIComponent(state.gameId)).then(function (data) {
      if (data && data.self_view) applyView(data.self_view);
    });
  }

  // ------------------------------------------------------------ websocket
  function connectSocket() {
    if (!state.gameId || !state.token || !window.WebSocket) return;
    var proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    var url = proto + "//" + window.location.host + "/api/games/" +
      encodeURIComponent(state.gameId) + "/ws?token=" + encodeURIComponent(state.token);
    var ws;
    try { ws = new WebSocket(url); } catch (e) { scheduleReconnect(); return; }
    state.ws = ws;
    ws.onopen = function () { state.wsRetry = 0; };
    ws.onmessage = function (ev) {
      var msg;
      try { msg = JSON.parse(ev.data); } catch (e) { return; }
      if (msg.type === "state_sync" && msg.view) applyView(msg.view);
      else if (msg.type === "error") announce("Rejected by host (" + msg.code + "): " + msg.detail, true);
    };
    ws.onclose = function (ev) {
      if (state.ws !== ws) return;
      state.ws = null;
      if (ev.code === 1008) {
        // Host refused this token (e.g. a request that was rejected or never approved).
        refresh().catch(function () { /* keep the last known view */ });
        return;
      }
      scheduleReconnect();
    };
    ws.onerror = function () { /* onclose handles retries */ };
  }

  function scheduleReconnect() {
    window.clearTimeout(state.wsTimer);
    var delay = Math.min(10000, 500 * Math.pow(2, state.wsRetry++));
    state.wsTimer = window.setTimeout(function () {
      refresh().catch(function () { /* offline */ });
      connectSocket();
    }, delay);
  }

  // ------------------------------------------------------------- rendering
  function applyView(view) {
    if (!view || typeof view.state_seq !== "number") return;
    if (view.state_seq < state.seq) return; // stale frame
    state.seq = view.state_seq;
    state.view = view;
    render();
  }

  function selfState() { return state.view && state.view.self_state; }

  function render() {
    var view = state.view;
    var me = selfState() || {};
    var status = view.status;
    var isHost = Boolean(me.is_host);

    $("game-phase").textContent = "Phase: " + (status === "lobby" ? "lobby (waiting to start)" :
      status === "active" ? "in progress" : "finished") +
      ". You are " + (isHost ? "the host and a player" : "a player") +
      " — request status: " + (me.status || "unknown") + ".";
    var cfg = view.config || {};
    var t = String(cfg.session_time_utc || "").slice(0, 5);
    var cdMin = cfg.session_cooldown_minutes || 1440;
    $("session-info").textContent = "Each player gains one action point " +
      (cdMin >= 1440 ? "every day at " + t + " UTC" :
        "every " + describeMinutes(cdMin) + " (anchored on " + t + " UTC)") +
      ". Board: " + (view.grid_size ? view.grid_size + " by " + view.grid_size :
        cfg.board_size ? cfg.board_size + " by " + cfg.board_size : "sized automatically at start") +
      ". Sessions completed: " + (view.session_number || 0) + ".";

    var inLobby = status === "lobby";
    $("host-panel").hidden = !(inLobby && isHost);
    $("waiting-section").hidden = !(inLobby && !isHost);
    if (inLobby && isHost) renderHostPanel(view);
    if (inLobby && !isHost) {
      $("waiting-text").textContent = me.status === "approved" ?
        "The host approved you. Waiting for the host to start the game." :
        me.status === "rejected" ? "The host declined your join request." :
        "Your join request is waiting for the host's approval.";
    }

    var onBoard = status === "active" || status === "finished";
    var participant = me.status === "alive" || me.status === "eliminated";
    document.querySelector("main").classList.toggle("in-game", onBoard);
    document.body.classList.toggle("in-game", onBoard);
    $("board-section").hidden = !onBoard;
    $("roster-section").hidden = !onBoard;
    $("log-section").hidden = !onBoard;
    $("status-panel").hidden = !(onBoard && participant);
    $("actions-panel").hidden = !(onBoard && participant);
    if (onBoard && !participant) {
      $("waiting-section").hidden = false;
      $("waiting-text").textContent = me.status === "rejected" ?
        "The host declined your join request. You can watch the board." :
        "You were not approved before the game started, so you are not playing. You can watch the board.";
    }

    if (onBoard) {
      if (participant) { renderStatus(me); renderActions(me, status); }
      renderBoard(view, me);
      renderRoster(view);
      renderLog(view);
      fitBoard(); // e.g. the victory banner appearing shrinks the board area
      if (state.menu) renderTileMenu(false);
    } else if (state.menu) {
      closeTileMenu(false);
    }
    renderJury(view, me);
    renderVictory(view);
  }

  function renderHostPanel(view) {
    var pending = view.pending_requests || [];
    $("pending-empty").hidden = pending.length > 0;
    var list = $("pending-list");
    var keep = {};
    pending.forEach(function (req) {
      keep[req.player_id] = true;
      var li = list.querySelector('li[data-player-id="' + req.player_id + '"]');
      if (!li) {
        li = document.createElement("li");
        li.setAttribute("data-player-id", req.player_id);
        var label = document.createElement("span");
        label.textContent = (req.flag ? req.flag + " " : "") + req.name + " (" + req.country_name + ") ";
        var approve = document.createElement("button");
        approve.type = "button";
        approve.className = "primary";
        approve.textContent = "Approve";
        approve.setAttribute("aria-label", "Approve " + req.name);
        approve.addEventListener("click", function () { decide(req.player_id, req.name, true); });
        var reject = document.createElement("button");
        reject.type = "button";
        reject.className = "danger";
        reject.textContent = "Reject";
        reject.setAttribute("aria-label", "Reject " + req.name);
        reject.addEventListener("click", function () { decide(req.player_id, req.name, false); });
        li.appendChild(label);
        li.appendChild(document.createTextNode(" "));
        li.appendChild(approve);
        li.appendChild(document.createTextNode(" "));
        li.appendChild(reject);
        list.appendChild(li);
      }
    });
    Array.prototype.slice.call(list.children).forEach(function (li) {
      if (!keep[li.getAttribute("data-player-id")]) li.remove();
    });

    var approved = (view.players || []).filter(function (p) { return p.status === "approved"; });
    var cfg = view.config || {};
    $("start-btn").setAttribute("aria-describedby", "start-hint");
    var hint = $("start-hint");
    if (!hint) {
      hint = document.createElement("p");
      hint.id = "start-hint";
      hint.className = "hint";
      $("host-panel").appendChild(hint);
    }
    hint.textContent = approved.length + " of " + cfg.max_players +
      " player slots filled (including you): " + approved.map(playerLabel).join(", ") +
      ". At least 2 players are needed to start.";

    if (!state.configDirty) {
      var active = document.activeElement;
      if (active !== $("cfg-max")) $("cfg-max").value = cfg.max_players;
      if (active !== $("cfg-start-points")) $("cfg-start-points").value = cfg.starting_points;
      if (active !== $("cfg-time")) $("cfg-time").value = String(cfg.session_time_utc || "").slice(0, 5);
      if (active !== $("cfg-cooldown")) $("cfg-cooldown").value = cfg.session_cooldown_minutes || 1440;
      if (active !== $("cfg-board")) $("cfg-board").value = cfg.board_size == null ? "" : cfg.board_size;
    }
  }

  function decide(playerId, name, approved) {
    api("POST", "/api/games/" + encodeURIComponent(state.gameId) + "/players/" +
      encodeURIComponent(playerId) + "/decision", { approved: approved })
      .then(function (data) {
        if (data && data.view) applyView(data.view);
        announce((approved ? "Approved " : "Rejected ") + name + ".");
      }).catch(fail);
  }

  function onSaveConfig(event) {
    event.preventDefault();
    var body = {};
    var m = intOrUndefined($("cfg-max").value);
    var s = intOrUndefined($("cfg-start-points").value);
    if (m !== undefined) body.max_players = m;
    if (s !== undefined) body.starting_points = s;
    if ($("cfg-time").value) body.session_time_utc = $("cfg-time").value;
    var cd = intOrUndefined($("cfg-cooldown").value);
    if (cd !== undefined) body.session_cooldown_minutes = cd;
    body.board_size = intOrUndefined($("cfg-board").value);
    if (body.board_size === undefined) body.board_size = null; // blank = automatic
    api("PATCH", "/api/games/" + encodeURIComponent(state.gameId) + "/config", body)
      .then(function (data) {
        state.configDirty = false;
        if (data && data.view) applyView(data.view);
        announce("Game settings saved.");
      }).catch(fail);
  }

  function onStart() {
    api("POST", "/api/games/" + encodeURIComponent(state.gameId) + "/start")
      .then(function (data) {
        if (data && data.view) applyView(data.view);
        announce("Game started on a " + data.grid_size + " by " + data.grid_size + " board.");
      }).catch(fail);
  }

  function renderStatus(me) {
    var who = findPlayer(me.player_id);
    $("stat-who").textContent = "You: " + me.name + (who ? " — " + (who.flag ? who.flag + " " : "") + who.country_name : "");
    var statusText;
    if (me.status === "eliminated") {
      statusText = "Status: Eliminated" + (me.killed_by_name ? " by " + me.killed_by_name : "") + " (0 hearts)";
    } else {
      statusText = "Status: Alive" + (me.ap === 0 ? " (out of points until the next session or a gift)" : "");
    }
    $("stat-status").textContent = statusText;
    $("stat-hearts").textContent = String(me.hearts);
    $("stat-ap").textContent = String(me.ap);
    $("stat-range").textContent = String(me.range);
  }

  function renderActions(me, status) {
    var canAct = status === "active" && me.status === "alive";
    var ap = Number(me.ap) || 0;
    var buttons = document.querySelectorAll("button.action");
    Array.prototype.forEach.call(buttons, function (btn) {
      var a = btn.getAttribute("data-action");
      var cost = a === "extend_range" ? 2 : 1;
      btn.disabled = !canAct || ap < cost;
      if (btn.hasAttribute("aria-pressed")) btn.setAttribute("aria-pressed", String(state.mode === a));
    });
    if (state.mode) {
      var modeBtn = document.querySelector('button.action[data-action="' + state.mode + '"]');
      if (!modeBtn || modeBtn.disabled) setMode(null);
    }
  }

  function setMode(mode) {
    state.mode = mode;
    var texts = {
      move: "Move selected: choose an empty tile next to you (up, down, left or right).",
      attack: "Attack selected: choose a player inside your range.",
      give_ap: "Give AP selected: choose a player inside your range to receive 1 point.",
    };
    $("mode-text").textContent = mode ? texts[mode] : "";
    $("cancel-mode").hidden = !mode;
    $("board").classList.toggle("targeting", Boolean(mode));
    Array.prototype.forEach.call(document.querySelectorAll("button.action[aria-pressed]"), function (btn) {
      btn.setAttribute("aria-pressed", String(btn.getAttribute("data-action") === mode));
    });
  }

  function onActionButton(event) {
    var action = event.currentTarget.getAttribute("data-action");
    if (action === "extend_range") {
      setMode(null);
      sendAction({ action_type: "extend_range" });
      return;
    }
    setMode(action);
    announce(ACTION_LABELS[action] + " selected. Choose a tile on the board.");
  }

  function sendAction(body) {
    return api("POST", "/api/games/" + encodeURIComponent(state.gameId) + "/actions", body)
      .then(function (data) {
        if (data && data.view) applyView(data.view);
        announce(describeOutcome(body, data));
      }).catch(fail);
  }

  function describeOutcome(body, data) {
    var me = selfState() || {};
    var target = body.target_player_id ? findPlayer(body.target_player_id) : null;
    var tName = target ? target.name : "the target";
    var suffix = " You have " + me.ap + " action points left.";
    switch (body.action_type) {
      case "move": return "Moved to tile x=" + body.target_x + ", y=" + body.target_y + "." + suffix;
      case "attack":
        if (data && data.event && data.event.eliminated_player_id) return "You eliminated " + tName + "." + suffix;
        return "Attack on " + tName + " landed." + suffix;
      case "give_ap": return "Gave 1 action point to " + tName + "." + suffix;
      case "extend_range": return "Range extended to " + me.range + "." + suffix;
      default: return "Done." + suffix;
    }
  }

  // ---------------------------------------------------------------- board
  function buildBoard(n) {
    var board = $("board");
    board.textContent = "";
    state.cells = [];
    state.gridSize = n;
    board.setAttribute("aria-rowcount", String(n));
    board.setAttribute("aria-colcount", String(n));
    for (var y = 0; y < n; y++) {
      var row = document.createElement("div");
      row.setAttribute("role", "row");
      row.setAttribute("aria-rowindex", String(y + 1));
      var rowCells = [];
      for (var x = 0; x < n; x++) {
        var cell = document.createElement("button");
        cell.type = "button";
        cell.setAttribute("role", "gridcell");
        cell.setAttribute("aria-colindex", String(x + 1));
        cell.setAttribute("data-x", String(x));
        cell.setAttribute("data-y", String(y));
        cell.tabIndex = -1;
        cell.addEventListener("click", onCellClick);
        cell.addEventListener("keydown", onCellKey);
        cell.addEventListener("focus", onCellFocus);
        row.appendChild(cell);
        rowCells.push(cell);
      }
      board.appendChild(row);
      state.cells.push(rowCells);
    }
    state.focus = { x: 0, y: 0 };
  }

  function renderBoard(view, me) {
    var n = view.grid_size || 0;
    if (!n) return;
    if (n !== state.gridSize) {
      buildBoard(n);
      if (typeof me.x === "number" && typeof me.y === "number") state.focus = { x: me.x, y: me.y };
      state.zoom = 1;
      fitBoard();
    }
    $("board-heading").textContent = "Board (" + n + " × " + n + ")";
    var occupants = {};
    (view.players || []).forEach(function (p) {
      if (p.status === "alive" && typeof p.x === "number") occupants[p.x + "," + p.y] = p;
    });
    var meAlive = me.status === "alive" && typeof me.x === "number";
    var r2 = (Number(me.range) || 0) * (Number(me.range) || 0);
    for (var y = 0; y < n; y++) {
      for (var x = 0; x < n; x++) {
        var cell = state.cells[y][x];
        var p = occupants[x + "," + y];
        var inRange = meAlive && ((x - me.x) * (x - me.x) + (y - me.y) * (y - me.y) <= r2);
        var isSelf = Boolean(p && p.player_id === me.player_id);
        var label = "Tile x " + x + ", y " + y + ": ";
        if (p) {
          label += playerLabel(p) + (isSelf ? ", you" : "") + (p.is_host ? ", host" : "");
        } else {
          label += "empty";
        }
        if (inRange && !isSelf) label += ", within your range";
        cell.setAttribute("aria-label", label);
        if (p) cell.title = label; else if (cell.title) cell.removeAttribute("title");
        var isSelected = Boolean(state.menu && state.menu.x === x && state.menu.y === y);
        cell.className = (isSelf ? "self" : p ? "occupied" : "") + (inRange && !isSelf ? " in-range" : "") +
          (isSelected ? " selected" : "");
        var text = p ? (p.flag || "") + "\n" + initials(p.name) : "";
        if (cell.getAttribute("data-text") !== text) {
          cell.setAttribute("data-text", text);
          cell.textContent = "";
          if (p) {
            var flag = document.createElement("span");
            flag.className = "cell-flag";
            flag.setAttribute("aria-hidden", "true");
            flag.textContent = p.flag || "";
            var tag = document.createElement("span");
            tag.className = "cell-tag";
            tag.setAttribute("aria-hidden", "true");
            tag.textContent = initials(p.name);
            cell.appendChild(flag);
            cell.appendChild(tag);
          }
        }
        cell.tabIndex = (x === state.focus.x && y === state.focus.y) ? 0 : -1;
      }
    }
  }

  function onCellFocus(event) {
    var c = event.currentTarget;
    var x = Number(c.getAttribute("data-x"));
    var y = Number(c.getAttribute("data-y"));
    if (x === state.focus.x && y === state.focus.y) return;
    var prev = state.cells[state.focus.y] && state.cells[state.focus.y][state.focus.x];
    if (prev) prev.tabIndex = -1;
    state.focus = { x: x, y: y };
    c.tabIndex = 0;
  }

  function focusCell(x, y) {
    var n = state.gridSize;
    x = Math.max(0, Math.min(n - 1, x));
    y = Math.max(0, Math.min(n - 1, y));
    var prev = state.cells[state.focus.y] && state.cells[state.focus.y][state.focus.x];
    if (prev) prev.tabIndex = -1;
    state.focus = { x: x, y: y };
    var cell = state.cells[y][x];
    cell.tabIndex = 0;
    cell.focus();
  }

  function onCellKey(event) {
    var x = state.focus.x, y = state.focus.y, n = state.gridSize;
    var handled = true;
    switch (event.key) {
      case "ArrowRight": focusCell(x + 1, y); break;
      case "ArrowLeft": focusCell(x - 1, y); break;
      case "ArrowDown": focusCell(x, y + 1); break;
      case "ArrowUp": focusCell(x, y - 1); break;
      case "Home": focusCell(0, event.ctrlKey ? 0 : y); break;
      case "End": focusCell(n - 1, event.ctrlKey ? n - 1 : y); break;
      case "Escape":
        if (state.menu) { closeTileMenu(true); break; }
        setMode(null); announce("Action selection cancelled."); break;
      default: handled = false;
    }
    if (handled) event.preventDefault();
  }

  function onCellClick(event) {
    var c = event.currentTarget;
    var x = Number(c.getAttribute("data-x"));
    var y = Number(c.getAttribute("data-y"));
    focusCell(x, y);
    var mode = state.mode;
    if (!mode) {
      // No action pre-selected: open the tile's own menu of options.
      if (state.menu && state.menu.x === x && state.menu.y === y) closeTileMenu(true);
      else openTileMenu(x, y);
      return;
    }
    closeTileMenu(false);
    setMode(null);
    var body = { action_type: mode, target_x: x, target_y: y };
    if (mode !== "move") {
      var occupant = null;
      (state.view.players || []).forEach(function (p) {
        if (p.status === "alive" && p.x === x && p.y === y) occupant = p;
      });
      if (occupant) body.target_player_id = occupant.player_id;
    }
    sendAction(body);
  }

  // ------------------------------------------------------ fit & zoom
  // Size tiles so the whole board fits the space left of the sidebar and
  // below the board header, clamped to [MIN_CELL, MAX_CELL]. Zoom multiplies
  // the fitted size; the board only scrolls when zoomed in or when even
  // MIN_CELL tiles cannot fit (very small screens with very large boards).
  function fitBoard() {
    var n = state.gridSize;
    var wrap = $("board-wrap"), board = $("board"), section = $("board-section");
    if (!n || section.hidden) return;
    // Huge boards drop the gap and draw grid lines inside each tile instead,
    // so every pixel goes to the tiles themselves.
    var gap = n > 60 ? 0 : n > 30 ? 1 : 2;
    var availW = wrap.clientWidth - 2;
    // Wide screens: the board area has a fixed height (the game view is one
    // screen tall). Narrow screens stack the sidebar below, so cap at ~80% of
    // the window height instead.
    var stacked = window.matchMedia && window.matchMedia("(max-width: 56rem)").matches;
    var availH = stacked ? Math.floor(window.innerHeight * 0.8) : wrap.clientHeight - 2;
    var side = Math.max(160, Math.min(availW, availH));
    var fit = Math.floor((side - gap * (n - 1)) / n);
    var cell = Math.round(Math.max(MIN_CELL, Math.min(MAX_CELL, fit)) * state.zoom);
    cell = Math.max(MIN_CELL, Math.min(MAX_CELL * 2, cell));
    board.style.setProperty("--cell", cell + "px");
    board.style.setProperty("--gap", gap + "px");
    board.setAttribute("data-gap", String(gap));
    board.setAttribute("data-density", cell >= 30 ? "full" : cell >= 16 ? "flag" : "dot");
    if (stacked) wrap.style.maxHeight = availH + "px"; else wrap.style.removeProperty("max-height");
    $("zoom-fit").disabled = state.zoom === 1;
    if (state.menu) positionTileMenu();
  }

  function setZoom(z) {
    state.zoom = Math.max(1, Math.min(8, z));
    fitBoard();
    var c = state.cells[state.focus.y] && state.cells[state.focus.y][state.focus.x];
    if (c && c.scrollIntoView) c.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  // ------------------------------------------------------------ tile menu
  function occupantAt(x, y) {
    var found = null;
    ((state.view && state.view.players) || []).forEach(function (p) {
      if (p.status === "alive" && p.x === x && p.y === y) found = p;
    });
    return found;
  }

  function openTileMenu(x, y) {
    state.menu = { x: x, y: y };
    state.menuSig = "";
    renderTileMenu(true);
    markSelected();
  }

  function closeTileMenu(refocus) {
    if (!state.menu) return;
    var m = state.menu;
    state.menu = null;
    state.menuSig = "";
    $("tile-menu").hidden = true;
    markSelected();
    if (refocus) focusCell(m.x, m.y);
  }

  function markSelected() {
    Array.prototype.forEach.call(document.querySelectorAll("#board .selected"), function (c) {
      c.classList.remove("selected");
    });
    if (state.menu) {
      var c = state.cells[state.menu.y] && state.cells[state.menu.y][state.menu.x];
      if (c) c.classList.add("selected");
    }
  }

  function menuButton(label, enabled, why, onClick) {
    var frag = document.createDocumentFragment();
    var b = document.createElement("button");
    b.type = "button";
    b.className = "primary";
    b.textContent = label;
    b.disabled = !enabled;
    b.addEventListener("click", onClick);
    frag.appendChild(b);
    if (!enabled && why) {
      var p = document.createElement("p");
      p.className = "why";
      p.textContent = why;
      frag.appendChild(p);
    }
    return frag;
  }

  function menuNote(text) {
    var p = document.createElement("p");
    p.className = "why";
    p.textContent = text;
    return p;
  }

  // Build the menu for the selected tile from the latest view. Rebuilt only
  // when its content changes so live updates don't steal keyboard focus.
  function renderTileMenu(focusFirst) {
    var m = state.menu;
    var view = state.view;
    if (!m || !view) return;
    var me = selfState() || {};
    var p = occupantAt(m.x, m.y);
    var isSelf = Boolean(p && p.player_id === me.player_id);
    var active = view.status === "active" && me.status === "alive" && typeof me.x === "number";
    var ap = Number(me.ap) || 0;
    var dx = active ? m.x - me.x : 0, dy = active ? m.y - me.y : 0;
    var r = Number(me.range) || 0;
    var inRange = active && dx * dx + dy * dy <= r * r;
    var adjacent = active && Math.abs(dx) + Math.abs(dy) === 1;

    var sig = [m.x, m.y, p ? p.player_id : "", isSelf, active, ap, inRange, adjacent, r].join("|");
    if (sig === state.menuSig && !focusFirst) { positionTileMenu(); return; }
    state.menuSig = sig;

    $("tile-menu-title").textContent = p ?
      (p.flag ? p.flag + " " : "") + p.name + (isSelf ? " (you)" : "") : "Empty tile";
    var detail = "Tile x " + m.x + ", y " + m.y + ".";
    if (p) detail += " " + p.country_name + (p.is_host ? ", host" : "") + ".";
    if (p && !isSelf && active) detail += inRange ? " Within your range." : " Outside your range of " + r + ".";
    $("tile-menu-detail").textContent = detail;

    var box = $("tile-menu-actions");
    box.textContent = "";
    var noPoints = "You need more action points.";
    if (!active) {
      box.appendChild(menuNote(view.status === "active" ? "You cannot act: you are not a living player." : "The game is not in progress."));
    } else if (isSelf) {
      box.appendChild(menuButton("Extend Range to " + (r + 1) + " (2 points)", ap >= 2, noPoints, function () {
        closeTileMenu(true);
        sendAction({ action_type: "extend_range" });
      }));
      box.appendChild(menuNote("To move, click an empty tile next to you."));
    } else if (p) {
      var why = !inRange ? "Out of range: move closer or extend your range." : noPoints;
      var ok = inRange && ap >= 1;
      box.appendChild(menuButton("Attack " + p.name + " (1 point)", ok, why, function () {
        closeTileMenu(true);
        sendAction({ action_type: "attack", target_x: m.x, target_y: m.y, target_player_id: p.player_id });
      }));
      box.appendChild(menuButton("Give AP to " + p.name + " (1 point)", ok, null, function () {
        closeTileMenu(true);
        sendAction({ action_type: "give_ap", target_x: m.x, target_y: m.y, target_player_id: p.player_id });
      }));
    } else if (adjacent) {
      box.appendChild(menuButton("Move here (1 point)", ap >= 1, noPoints, function () {
        closeTileMenu(false);
        sendAction({ action_type: "move", target_x: m.x, target_y: m.y }).then(function () {
          focusCell(m.x, m.y);
        });
      }));
    } else {
      box.appendChild(menuNote("You can only move one tile at a time: up, down, left or right of your own tile."));
    }

    $("tile-menu").hidden = false;
    positionTileMenu();
    if (focusFirst) {
      var first = box.querySelector("button:not([disabled])") || $("tile-menu-close");
      first.focus();
    }
  }

  // Place the menu beside the selected tile, kept inside the board section.
  function positionTileMenu() {
    var m = state.menu, menu = $("tile-menu"), section = $("board-section");
    if (!m || menu.hidden) return;
    var cell = state.cells[m.y] && state.cells[m.y][m.x];
    if (!cell) return;
    var sr = section.getBoundingClientRect();
    var cr = cell.getBoundingClientRect();
    var mw = menu.offsetWidth, mh = menu.offsetHeight;
    var left = cr.right - sr.left + 6;
    if (left + mw > sr.width - 4) left = cr.left - sr.left - mw - 6;
    left = Math.max(4, Math.min(left, sr.width - mw - 4));
    var top = cr.top - sr.top;
    top = Math.max(4, Math.min(top, sr.height - mh - 4));
    menu.style.left = left + "px";
    menu.style.top = top + "px";
  }

  function onMenuKey(event) {
    if (event.key === "Escape") { event.preventDefault(); closeTileMenu(true); }
  }

  function onDocumentClick(event) {
    if (!state.menu) return;
    var t = event.target;
    if ($("tile-menu").contains(t)) return;
    if (t.closest && (t.closest("#board") || t.closest(".roster-btn"))) return;
    closeTileMenu(false);
  }

  // ------------------------------------------------------- roster & log
  function renderRoster(view) {
    var list = $("roster");
    list.textContent = "";
    (view.players || []).forEach(function (p) {
      if (p.status !== "alive" && p.status !== "eliminated") return;
      var li = document.createElement("li");
      var tags = (p.is_host ? " [host]" : "") + (p.player_id === state.playerId ? " [you]" : "");
      if (p.status === "alive" && typeof p.x === "number") {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "roster-btn";
        b.setAttribute("aria-label", "Show " + playerLabel(p) + tags + " on the board, at x " + p.x + ", y " + p.y);
        var name = document.createElement("span");
        name.textContent = (p.flag ? p.flag + " " : "") + playerLabel(p) + tags;
        var where = document.createElement("span");
        where.className = "muted";
        where.textContent = "(" + p.x + ", " + p.y + ")";
        b.appendChild(name);
        b.appendChild(where);
        b.addEventListener("click", function () {
          focusCell(p.x, p.y);
          openTileMenu(p.x, p.y);
        });
        li.appendChild(b);
      } else {
        li.textContent = (p.flag ? p.flag + " " : "") + playerLabel(p) + tags + ": eliminated" +
          (p.killed_by_name ? " by " + p.killed_by_name : "");
      }
      list.appendChild(li);
    });
    var jury = document.createElement("li");
    jury.textContent = "Jury members (eliminated players): " + (view.jury_member_count || 0);
    list.appendChild(jury);
  }

  function renderLog(view) {
    var list = $("log");
    list.textContent = "";
    var items = [];
    (view.eliminations || []).forEach(function (e) {
      items.push({ seq: e.seq, text: e.victim_name + " was eliminated by " + e.killer_name + "." });
    });
    (view.private_notices || []).forEach(function (n) {
      items.push({ seq: n.seq, text: "Private: " + n.message });
      if (!state.seenNotices[n.notice_id]) {
        state.seenNotices[n.notice_id] = true;
      }
    });
    items.sort(function (a, b) { return b.seq - a.seq; });
    $("log-count").textContent = items.length ? "(" + items.length + (items.length === 1 ? " entry)" : " entries)") : "(empty)";
    if (!items.length) items.push({ text: "Nothing has happened yet." });
    items.slice(0, 50).forEach(function (it) {
      var li = document.createElement("li");
      li.textContent = it.text;
      list.appendChild(li);
    });
  }

  // ------------------------------------------------------------------ jury
  function renderJury(view, me) {
    var show = view.status === "active" && me.status === "eliminated";
    $("jury-panel").hidden = !show;
    if (!show) return;
    var select = $("jury-select");
    var alive = (view.players || []).filter(function (p) { return p.status === "alive"; });
    var wanted = alive.map(function (p) { return p.player_id; }).join(",");
    if (select.getAttribute("data-options") !== wanted) {
      var previous = select.value;
      select.textContent = "";
      alive.forEach(function (p) {
        var opt = document.createElement("option");
        opt.value = p.player_id;
        opt.textContent = playerLabel(p);
        select.appendChild(opt);
      });
      select.setAttribute("data-options", wanted);
      if (previous && wanted.indexOf(previous) !== -1) select.value = previous;
      else if (me.jury_vote_target_id) select.value = me.jury_vote_target_id;
    }
    var target = me.jury_vote_target_id ? findPlayer(me.jury_vote_target_id) : null;
    $("jury-current").textContent = target ?
      "Your current vote: " + target.name + "." : "You have not voted this session.";
  }

  function castVote(candidateId) {
    api("POST", "/api/games/" + encodeURIComponent(state.gameId) + "/jury-vote", { candidate_id: candidateId })
      .then(function (data) {
        if (data && data.view) applyView(data.view);
        var p = candidateId ? findPlayer(candidateId) : null;
        announce(p ? "Jury vote recorded for " + p.name + "." : "You abstained this session.");
      }).catch(fail);
  }

  function renderVictory(view) {
    var finished = view.status === "finished";
    $("victory-section").hidden = !finished;
    if (!finished) return;
    var w = view.winner_id ? findPlayer(view.winner_id) : null;
    $("victory-text").textContent = w ?
      "Victory! " + playerLabel(w) + " is the last player standing and wins the game." :
      "The game is finished.";
  }

  // ------------------------------------------------------------------ init
  function init() {
    $("create-form").addEventListener("submit", onCreate);
    $("join-form").addEventListener("submit", onJoin);
    $("config-form").addEventListener("submit", onSaveConfig);
    $("config-form").addEventListener("input", function () { state.configDirty = true; });
    $("start-btn").addEventListener("click", onStart);
    $("leave-btn").addEventListener("click", leaveGame);
    $("cancel-mode").addEventListener("click", function () { setMode(null); announce("Action selection cancelled."); });
    Array.prototype.forEach.call(document.querySelectorAll("button.action"), function (btn) {
      btn.addEventListener("click", onActionButton);
    });
    $("jury-vote-btn").addEventListener("click", function () {
      var v = $("jury-select").value;
      if (!v) { announce("Error: choose a living player to vote for.", true); return; }
      castVote(v);
    });
    $("jury-abstain-btn").addEventListener("click", function () { castVote(null); });
    $("tile-menu").addEventListener("keydown", onMenuKey);
    $("tile-menu-close").addEventListener("click", function () { closeTileMenu(true); });
    document.addEventListener("click", onDocumentClick);
    $("zoom-in").addEventListener("click", function () { setZoom(state.zoom * 1.5); });
    $("zoom-out").addEventListener("click", function () { setZoom(state.zoom / 1.5); });
    $("zoom-fit").addEventListener("click", function () { setZoom(1); });
    $("board-wrap").addEventListener("scroll", function () { if (state.menu) positionTileMenu(); }, { passive: true });
    var resizeTimer = null;
    window.addEventListener("resize", function () {
      window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(fitBoard, 80);
    });

    loadCountries().then(function () {
      var saved = loadSession();
      if (saved && saved.gameId && saved.token) {
        state.gameId = saved.gameId;
        state.playerId = saved.playerId;
        state.token = saved.token;
        api("GET", "/api/games/" + encodeURIComponent(saved.gameId)).then(function (data) {
          if (data && data.self_view) {
            enterGame(saved.gameId, saved.playerId, saved.token, data.self_view);
            announce("Reconnected to game " + saved.gameId + ".");
          } else {
            throw new Error("no view");
          }
        }).catch(function () {
          state.gameId = state.playerId = state.token = null;
          clearSession();
        });
      }
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

/* WorldPeace game engine for the browser-hosted version.
 *
 * A JavaScript port of install/src/worldpeace/{rules,engine}.py and the
 * session-boundary maths of scheduler.py. It runs only in the HOST's browser
 * tab: the host is the single authority that validates every request and
 * computes every rule, exactly like the Python server. Other players only
 * ever receive their own Fog-of-War view (projectView).
 *
 * Same rules, same error codes, same view shape as the Python version, so the
 * user interface (app.js) works unchanged on top of either one.
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------- constants
  var INITIAL_HEARTS = 3;
  var INITIAL_RANGE = 3;
  var MOVE_AP_COST = 1;
  var ATTACK_AP_COST = 1;
  var GIVE_AP_COST = 1;
  var EXTEND_RANGE_AP_COST = 2;
  var JURY_VOTE_THRESHOLD = 3;
  var JURY_BONUS_AP = 1;
  var SESSION_AP_GRANT = 1;
  var MIN_BOARD_SIZE = 5;
  var MAX_BOARD_SIZE = 100;
  var MIN_COOLDOWN = 1;
  var MAX_COOLDOWN = 24 * 60;
  var MAX_PRIVATE_NOTICES = 50;
  var MINUTE_MS = 60 * 1000;

  // --------------------------------------------------------------- errors
  function RuleViolation(code, detail) {
    this.name = "RuleViolation";
    this.code = code;
    this.detail = detail;
    this.message = code + ": " + detail;
  }
  RuleViolation.prototype = Object.create(Error.prototype);
  RuleViolation.prototype.constructor = RuleViolation;

  function fail(code, detail) { throw new RuleViolation(code, detail); }

  // ---------------------------------------------------------------- utils
  function randomBytes(n) {
    var b = new Uint8Array(n);
    root.crypto.getRandomValues(b);
    return b;
  }
  function hexId(len) {
    var b = randomBytes(Math.ceil(len / 2)), s = "";
    for (var i = 0; i < b.length; i++) s += ("0" + b[i].toString(16)).slice(-2);
    return s.slice(0, len);
  }
  function token() {
    var b = randomBytes(24), s = "";
    for (var i = 0; i < b.length; i++) s += String.fromCharCode(b[i]);
    return root.btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }
  function randomInt(n) { // uniform 0..n-1
    var b = new Uint32Array(1), limit = Math.floor(0x100000000 / n) * n;
    do { root.crypto.getRandomValues(b); } while (b[0] >= limit);
    return b[0] % n;
  }
  function isInt(v) { return typeof v === "number" && Number.isInteger(v); }
  function nowIso(clock) { return new Date(clock()).toISOString(); }
  function singleLine(t) { return String(t).replace(/[\r\n]+/g, " ").split(/\s+/).filter(Boolean).join(" "); }

  // ---------------------------------------------------------------- rules
  function computeGridSize(playerCount) {
    if (!isInt(playerCount) || playerCount < 2) throw new Error("player_count must be an integer >= 2");
    return Math.max(5, Math.ceil(Math.sqrt(16 * playerCount)));
  }
  function inVicinity(a, b, r) {
    if (r < 0) return false;
    var dx = a[0] - b[0], dy = a[1] - b[1];
    return dx * dx + dy * dy <= r * r;
  }
  function isOrthogonalStep(a, b) { return Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) === 1; }
  function inBounds(c, n) { return c[0] >= 0 && c[0] < n && c[1] >= 0 && c[1] < n; }

  // "HH:MM" (or "HH:MM:SS") in UTC; returns canonical "HH:MM:SS".
  function normalizeTime(value) {
    var m = /^(\d{1,2}):(\d{2})(?::(\d{2}))?$/.exec(String(value == null ? "" : value).trim());
    if (!m) fail("INVALID_CONFIG", "session_time_utc must look like HH:MM.");
    var h = +m[1], mi = +m[2], s = m[3] ? +m[3] : 0;
    if (h > 23 || mi > 59 || s > 59) fail("INVALID_CONFIG", "session_time_utc is not a valid time of day.");
    function two(n) { return ("0" + n).slice(-2); }
    return two(h) + ":" + two(mi) + ":" + two(s);
  }

  function makeConfig(c) {
    c = c || {};
    var cfg = {
      max_players: c.max_players === undefined ? 14 : c.max_players,
      session_time_utc: normalizeTime(c.session_time_utc === undefined ? "22:00" : c.session_time_utc),
      starting_points: c.starting_points === undefined ? 0 : c.starting_points,
      board_size: c.board_size === undefined ? null : c.board_size,
      session_cooldown_minutes: c.session_cooldown_minutes === undefined ? MAX_COOLDOWN : c.session_cooldown_minutes,
    };
    if (!isInt(cfg.max_players) || cfg.max_players < 2) fail("INVALID_CONFIG", "max_players must be an integer >= 2.");
    if (!isInt(cfg.starting_points) || cfg.starting_points < 0) fail("INVALID_CONFIG", "starting_points must be an integer >= 0.");
    if (cfg.board_size !== null && (!isInt(cfg.board_size) || cfg.board_size < MIN_BOARD_SIZE || cfg.board_size > MAX_BOARD_SIZE)) {
      fail("INVALID_CONFIG", "board_size must be an integer from " + MIN_BOARD_SIZE + " to " + MAX_BOARD_SIZE + ", or empty for automatic.");
    }
    if (!isInt(cfg.session_cooldown_minutes) || cfg.session_cooldown_minutes < MIN_COOLDOWN || cfg.session_cooldown_minutes > MAX_COOLDOWN) {
      fail("INVALID_CONFIG", "session_cooldown_minutes must be an integer from " + MIN_COOLDOWN + " to " + MAX_COOLDOWN + ".");
    }
    return cfg;
  }

  // ------------------------------------------------------ session timing
  // Boundaries lie on session_time_utc + k * cooldown (k any integer); the
  // first one is strictly after the game started. Same maths as scheduler.py.
  function firstBoundary(startedMs, sessionTime, periodMs) {
    var d = new Date(startedMs), p = sessionTime.split(":");
    var anchor = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), +p[0], +p[1], +(p[2] || 0));
    var steps = Math.floor((startedMs - anchor) / periodMs) + 1;
    return anchor + steps * periodMs;
  }
  function dueBoundaries(startedMs, sessionTime, periodMs, nowMs, afterMs, limit) {
    var b = firstBoundary(startedMs, sessionTime, periodMs);
    if (afterMs != null && b <= afterMs) b += (Math.floor((afterMs - b) / periodMs) + 1) * periodMs;
    var out = [];
    while (b <= nowMs && out.length < limit) { out.push(b); b += periodMs; }
    return out;
  }
  function nextBoundary(startedMs, sessionTime, periodMs, nowMs) {
    var b = firstBoundary(startedMs, sessionTime, periodMs);
    if (b <= nowMs) b += (Math.floor((nowMs - b) / periodMs) + 1) * periodMs;
    return b;
  }

  // --------------------------------------------------------------- engine
  function Engine(state, opts) {
    opts = opts || {};
    this.clock = opts.clock || Date.now;
    this.countries = opts.countries || (root.WP && root.WP.COUNTRIES) || [];
    this.s = state;
  }

  Engine.create = function (hostName, hostCountry, config, opts) {
    opts = opts || {};
    var clock = opts.clock || Date.now;
    var engine = new Engine({
      game_id: opts.game_id || hexId(12),
      host_id: null,
      status: "lobby",
      state_seq: 0,
      grid_size: null,
      config: makeConfig(config),
      players: [],
      jury_votes: {},
      eliminations: [],
      winner_id: null,
      session_number: 0,
      created_at: nowIso(clock),
      started_at: null,
      last_session_tick_at: null,
      last_boundary_ms: null,
    }, opts);
    var reg = engine.registerHost(hostName, hostCountry);
    return { engine: engine, host_id: reg.player_id, host_token: reg.token };
  };

  Engine.fromSnapshot = function (snapshot, opts) {
    return new Engine(JSON.parse(JSON.stringify(snapshot)), opts);
  };

  var E = Engine.prototype;

  E.exportSnapshot = function () { return JSON.parse(JSON.stringify(this.s)); };
  E.player = function (id) {
    for (var i = 0; i < this.s.players.length; i++) if (this.s.players[i].player_id === id) return this.s.players[i];
    return null;
  };
  E.authenticate = function (tok) {
    if (typeof tok !== "string" || !tok) return null;
    for (var i = 0; i < this.s.players.length; i++) if (this.s.players[i].token === tok) return this.s.players[i].player_id;
    return null;
  };
  E.country = function (code) {
    var up = String(code || "").trim().toUpperCase();
    for (var i = 0; i < this.countries.length; i++) if (this.countries[i].code === up) return this.countries[i];
    return null;
  };
  E.approved = function () {
    return this.s.players.filter(function (p) { return p.status === "approved" || p.status === "alive" || p.status === "eliminated"; });
  };
  E.alive = function () { return this.s.players.filter(function (p) { return p.status === "alive"; }); };
  E.bump = function () { this.s.state_seq += 1; };

  E.requireHost = function (actorId) {
    var a = this.player(actorId);
    if (!a) fail("UNKNOWN_PLAYER", "Unknown player " + actorId + ".");
    if (!a.is_host || actorId !== this.s.host_id) fail("UNAUTHORIZED_HOST", "Only the game host may perform this action.");
    return a;
  };

  E.validateRegistration = function (name, countryCode) {
    var cleaned = typeof name === "string" ? name.trim() : "";
    if (!cleaned) fail("INVALID_CONFIG", "Player name must be non-empty.");
    if (cleaned.length > 40) fail("INVALID_CONFIG", "Player name must be at most 40 characters.");
    var c = this.country(countryCode);
    if (!c) fail("INVALID_COUNTRY", "Unsupported country code: " + countryCode + ".");
    var lowered = cleaned.toLowerCase();
    this.s.players.forEach(function (p) {
      if (p.status === "rejected") return;
      if (p.name.trim().toLowerCase() === lowered) fail("DUPLICATE_NAME", "Player name " + cleaned + " is already taken.");
      if (p.country_code === c.code) fail("DUPLICATE_COUNTRY", "Country " + c.code + " (" + c.name + ") is already claimed.");
    });
    return { name: cleaned, code: c.code };
  };

  E.newPlayer = function (reg, isHost, status) {
    var rec = {
      player_id: hexId(12), token: token(), name: reg.name, country_code: reg.code,
      email: null, is_host: isHost, status: status, requested_at: nowIso(this.clock),
      x: null, y: null, hearts: INITIAL_HEARTS, ap: 0, range: INITIAL_RANGE,
      killed_by_id: null, eliminated_at: null, private_notices: [],
    };
    this.s.players.push(rec);
    this.bump();
    return rec;
  };

  E.registerHost = function (name, countryCode) {
    if (this.s.status !== "lobby") fail("GAME_ALREADY_STARTED", "Cannot register host after game has started.");
    if (this.s.host_id) fail("INVALID_CONFIG", "Host is already registered for this game.");
    var rec = this.newPlayer(this.validateRegistration(name, countryCode), true, "approved");
    this.s.host_id = rec.player_id;
    return rec;
  };

  E.requestJoin = function (name, countryCode) {
    if (this.s.status !== "lobby") fail("GAME_ALREADY_STARTED", "Cannot join after game has started.");
    if (this.approved().length >= this.s.config.max_players) fail("LOBBY_FULL", "Lobby has already reached max_players capacity.");
    return this.newPlayer(this.validateRegistration(name, countryCode), false, "pending");
  };

  E.updateConfig = function (actorId, changes) {
    this.requireHost(actorId);
    if (this.s.status !== "lobby") fail("GAME_ALREADY_STARTED", "Cannot update config after game has started.");
    changes = changes || {};
    var cur = this.s.config, next = {};
    ["max_players", "session_time_utc", "starting_points", "session_cooldown_minutes"].forEach(function (k) {
      next[k] = changes[k] === undefined || changes[k] === null ? cur[k] : changes[k];
    });
    // board_size: omitted keeps the current value; explicit null means automatic.
    next.board_size = Object.prototype.hasOwnProperty.call(changes, "board_size") ? changes.board_size : cur.board_size;
    var cfg = makeConfig(next);
    if (cfg.max_players < this.approved().length) fail("INVALID_CONFIG", "max_players cannot be lower than current approved player count.");
    this.s.config = cfg;
    this.bump();
    return cfg;
  };

  E.decideJoin = function (actorId, playerId, approved) {
    this.requireHost(actorId);
    if (this.s.status !== "lobby") fail("GAME_ALREADY_STARTED", "Cannot decide join requests after game has started.");
    var t = this.player(playerId);
    if (!t) fail("UNKNOWN_PLAYER", "Unknown player " + playerId + ".");
    if (t.status !== "pending") fail("INVALID_ACTION", "Player is not pending approval (status=" + t.status + ").");
    if (approved) {
      if (this.approved().length >= this.s.config.max_players) fail("LOBBY_FULL", "Cannot approve: lobby is at max_players capacity.");
      t.status = "approved";
    } else {
      t.status = "rejected";
    }
    this.bump();
    return t.status;
  };

  E.startGame = function (actorId, spawnPositions) {
    this.requireHost(actorId);
    if (this.s.status !== "lobby") fail("GAME_ALREADY_STARTED", "Game has already started.");
    var approved = this.approved();
    if (approved.length < 2) fail("NOT_ENOUGH_PLAYERS", "At least 2 approved players are required to start the game.");
    var n = this.s.config.board_size === null ? computeGridSize(approved.length) : this.s.config.board_size;
    if (n * n < approved.length) fail("INVALID_CONFIG", "A " + n + "x" + n + " board cannot fit " + approved.length + " players.");

    var spots = {};
    if (spawnPositions) {
      approved.forEach(function (p) {
        var c = spawnPositions[p.player_id];
        if (!c || !inBounds(c, n)) fail("INVALID_CONFIG", "Invalid spawn coordinate for " + p.player_id + ".");
        if (spots[c[0] + "," + c[1]]) fail("INVALID_CONFIG", "Duplicate spawn coordinate.");
        spots[c[0] + "," + c[1]] = c;
        p.x = c[0]; p.y = c[1];
      });
    } else {
      approved.forEach(function (p) {
        var x, y;
        do { x = randomInt(n); y = randomInt(n); } while (spots[x + "," + y]);
        spots[x + "," + y] = true;
        p.x = x; p.y = y;
      });
    }
    var sp = this.s.config.starting_points;
    approved.forEach(function (p) {
      p.hearts = INITIAL_HEARTS; p.range = INITIAL_RANGE; p.ap = sp;
      p.status = "alive"; p.killed_by_id = null; p.eliminated_at = null;
    });
    this.s.grid_size = n;
    this.s.status = "active";
    this.s.started_at = nowIso(this.clock);
    this.bump();
    return n;
  };

  E.notice = function (player, kind, message, fromId) {
    player.private_notices.push({
      notice_id: hexId(12), seq: this.s.state_seq, kind: kind, message: message,
      created_at: nowIso(this.clock), from_player_id: fromId || null,
    });
    if (player.private_notices.length > MAX_PRIVATE_NOTICES) {
      player.private_notices.splice(0, player.private_notices.length - MAX_PRIVATE_NOTICES);
    }
  };

  E.resolveTarget = function (a) {
    var hasId = a.target_player_id != null, hasX = a.target_x != null, hasY = a.target_y != null;
    if (hasX !== hasY) fail("INVALID_ACTION", "Both target_x and target_y must be provided together.");
    if (hasId) {
      var t = this.player(a.target_player_id);
      if (!t || t.status === "pending" || t.status === "rejected") fail("UNKNOWN_TARGET", "Unknown target player.");
      if (hasX && (t.status !== "alive" || t.x !== a.target_x || t.y !== a.target_y)) {
        fail("INVALID_ACTION", "target_player_id does not occupy the specified (target_x, target_y) tile.");
      }
      return t;
    }
    if (hasX) {
      if (!inBounds([a.target_x, a.target_y], this.s.grid_size)) fail("UNKNOWN_TARGET", "Coordinates are out of bounds.");
      var found = this.alive().filter(function (p) { return p.x === a.target_x && p.y === a.target_y; })[0];
      if (!found) fail("UNKNOWN_TARGET", "No living player at tile (" + a.target_x + ", " + a.target_y + ").");
      return found;
    }
    fail("INVALID_ACTION", "Action " + a.action_type + " requires target_player_id or (target_x, target_y).");
  };

  E.applyAction = function (actorId, a) {
    if (this.s.status !== "active" || !this.s.grid_size) fail("GAME_NOT_ACTIVE", "Actions are only allowed while game is active.");
    a = a || {};
    ["target_x", "target_y"].forEach(function (k) {
      if (a[k] != null && !isInt(a[k])) fail("INVALID_ACTION", k + " must be an integer.");
    });
    var actor = this.player(actorId);
    if (!actor) fail("UNKNOWN_PLAYER", "Unknown player.");
    if (actor.status === "pending" || actor.status === "rejected") fail("PLAYER_NOT_APPROVED", "Player is not an approved participant.");
    if (actor.status !== "alive" || actor.x == null) fail("ACTOR_DEAD", "Eliminated players cannot perform actions.");
    var n = this.s.grid_size, self = this;

    if (a.action_type === "move") {
      if (a.target_x == null || a.target_y == null) fail("INVALID_ACTION", "Move action requires target_x and target_y.");
      if (actor.ap < MOVE_AP_COST) fail("INSUFFICIENT_AP", "Move requires 1 AP.");
      var to = [a.target_x, a.target_y];
      if (!inBounds(to, n)) fail("INVALID_MOVE", "Target coordinates are outside the " + n + "x" + n + " grid.");
      if (!isOrthogonalStep([actor.x, actor.y], to)) fail("INVALID_MOVE", "A move must be exactly 1 orthogonal step.");
      if (this.alive().some(function (p) { return p.x === to[0] && p.y === to[1]; })) fail("INVALID_MOVE", "That tile is occupied by a living player.");
      actor.ap -= MOVE_AP_COST; actor.x = to[0]; actor.y = to[1];
      this.bump();
      return { state_seq: this.s.state_seq, public_event: { type: "move", player_id: actor.player_id, x: actor.x, y: actor.y } };
    }

    if (a.action_type === "extend_range") {
      if (actor.ap < EXTEND_RANGE_AP_COST) fail("INSUFFICIENT_AP", "Extend range requires 2 AP.");
      actor.ap -= EXTEND_RANGE_AP_COST; actor.range += 1;
      this.bump();
      return { state_seq: this.s.state_seq, public_event: { type: "state_updated" } };
    }

    if (a.action_type === "attack" || a.action_type === "give_ap") {
      var t = this.resolveTarget(a);
      var attack = a.action_type === "attack";
      if (t.player_id === actor.player_id) fail("SELF_TARGET", attack ? "Cannot attack yourself." : "Cannot give AP to yourself.");
      if (t.status !== "alive" || t.x == null) fail("TARGET_DEAD", "Target player is eliminated.");
      if (actor.ap < 1) fail("INSUFFICIENT_AP", (attack ? "Attack" : "Give AP") + " requires 1 AP.");
      if (!inVicinity([actor.x, actor.y], [t.x, t.y], actor.range)) {
        fail("OUT_OF_RANGE", "Target is outside your range of " + actor.range + ".");
      }
      if (!attack) {
        actor.ap -= GIVE_AP_COST; t.ap += GIVE_AP_COST;
        this.bump();
        this.notice(t, "ap_received", "You received 1 AP from " + actor.name + " (" + actor.country_code + ").", actor.player_id);
        return { state_seq: this.s.state_seq, public_event: { type: "state_updated" } };
      }
      actor.ap -= ATTACK_AP_COST; t.hearts -= 1;
      this.bump();
      if (t.hearts <= 0) {
        var when = nowIso(this.clock);
        t.hearts = 0; t.status = "eliminated"; t.ap = 0; t.x = null; t.y = null;
        t.killed_by_id = actor.player_id; t.eliminated_at = when;
        this.s.eliminations.push({
          victim_id: t.player_id, victim_name: t.name, victim_country_code: t.country_code,
          killer_id: actor.player_id, killer_name: actor.name, killer_country_code: actor.country_code,
          eliminated_at: when, seq: this.s.state_seq,
        });
        this.notice(t, "eliminated", "You were eliminated by " + actor.name + " (" + actor.country_code + ").", actor.player_id);
        var left = this.alive();
        if (left.length === 1) { this.s.status = "finished"; this.s.winner_id = left[0].player_id; }
        return {
          state_seq: this.s.state_seq, eliminated_player_id: t.player_id, winner_id: this.s.winner_id,
          public_event: { type: "elimination", victim_id: t.player_id, killer_id: actor.player_id, winner_id: this.s.winner_id, eliminated_player_id: t.player_id },
        };
      }
      self.notice(t, "damage_received", "You took 1 damage from an unknown attacker.", null);
      return { state_seq: this.s.state_seq, public_event: { type: "state_updated" } };
    }

    fail("INVALID_ACTION", "Unsupported action type: " + a.action_type + ".");
  };

  E.castJuryVote = function (jurorId, candidateId) {
    if (this.s.status !== "active") fail("GAME_NOT_ACTIVE", "Jury voting is only allowed while game is active.");
    var j = this.player(jurorId);
    if (!j) fail("UNKNOWN_PLAYER", "Unknown juror.");
    if (j.status === "pending" || j.status === "rejected") fail("PLAYER_NOT_APPROVED", "Unapproved players cannot join the Jury.");
    if (j.status !== "eliminated") fail("JUROR_NOT_ELIMINATED", "Only eliminated players belong to The Jury and may vote.");
    if (candidateId != null) {
      var c = this.player(candidateId);
      if (!c || c.status === "pending" || c.status === "rejected") fail("INVALID_JURY_CANDIDATE", "Unknown Jury candidate.");
      if (c.status !== "alive") fail("TARGET_DEAD", "Jury candidate is eliminated.");
    }
    this.s.jury_votes[jurorId] = candidateId == null ? null : candidateId;
    this.bump();
  };

  E.advanceSessionTick = function (tickMs) {
    if (this.s.status !== "active") return { tick_applied: false, session_number: this.s.session_number };
    var when = new Date(tickMs == null ? this.clock() : tickMs).toISOString();
    this.bump();
    this.s.session_number += 1;
    this.s.last_session_tick_at = when;
    var counts = {}, self = this;
    Object.keys(this.s.jury_votes).forEach(function (juror) {
      var cand = self.s.jury_votes[juror];
      if (cand == null) return;
      var c = self.player(cand);
      if (c && c.status === "alive") counts[cand] = (counts[cand] || 0) + 1;
    });
    this.s.jury_votes = {};
    var bonus = [];
    this.alive().forEach(function (p) {
      var extra = (counts[p.player_id] || 0) >= JURY_VOTE_THRESHOLD ? JURY_BONUS_AP : 0;
      p.ap += SESSION_AP_GRANT + extra;
      self.notice(p, "session_ap", "Session " + self.s.session_number + ": +" + SESSION_AP_GRANT + " AP acquired.", null);
      if (extra) {
        bonus.push(p.player_id);
        self.notice(p, "jury_bonus", "Session " + self.s.session_number + ": +" + extra + " Jury bonus AP awarded.", null);
      }
    });
    return { tick_applied: true, session_number: this.s.session_number, jury_bonus_recipients: bonus };
  };

  // Apply due scheduled sessions (at most `limit` per call, so a long gap is
  // caught up in batches). Returns how many were applied.
  E.catchUpSessions = function (nowMs, limit) {
    if (this.s.status !== "active" || !this.s.started_at) return 0;
    var period = this.s.config.session_cooldown_minutes * MINUTE_MS;
    var due = dueBoundaries(Date.parse(this.s.started_at), this.s.config.session_time_utc, period,
      nowMs, this.s.last_boundary_ms, limit || 50);
    for (var i = 0; i < due.length; i++) {
      if (!this.advanceSessionTick(due[i]).tick_applied) break;
      this.s.last_boundary_ms = due[i];
    }
    return i;
  };

  E.nextSessionAt = function (nowMs) {
    if (this.s.status !== "active" || !this.s.started_at) return null;
    return nextBoundary(Date.parse(this.s.started_at), this.s.config.session_time_utc,
      this.s.config.session_cooldown_minutes * MINUTE_MS, nowMs);
  };

  // Strict Fog of War: other players' AP, hearts, range, tokens and votes never leave the host.
  E.projectView = function (viewerId) {
    var s = this.s, self = this, viewer = viewerId ? this.player(viewerId) : null;
    if (viewerId && !viewer) fail("UNKNOWN_PLAYER", "Unknown viewer.");
    var players = [], pending = [], jury = 0;
    s.players.forEach(function (p) {
      if (p.status === "pending") { pending.push(p); return; }
      if (p.status === "rejected") return;
      if (p.status === "eliminated") jury += 1;
      var c = self.country(p.country_code), killer = p.killed_by_id ? self.player(p.killed_by_id) : null;
      var dead = p.status === "eliminated";
      players.push({
        player_id: p.player_id, name: p.name, country_code: c.code, country_name: c.name, flag: c.flag,
        status: p.status, is_host: p.is_host,
        x: p.status === "alive" ? p.x : null, y: p.status === "alive" ? p.y : null,
        killed_by_id: dead ? p.killed_by_id : null, killed_by_name: dead && killer ? killer.name : null,
      });
    });
    var pendingViews = [];
    if (viewer && viewer.player_id === s.host_id) {
      pendingViews = pending.map(function (p) {
        var c = self.country(p.country_code);
        return { player_id: p.player_id, name: p.name, country_code: c.code, country_name: c.name, flag: c.flag, requested_at: p.requested_at };
      });
    }
    var selfState = null, notices = [];
    if (viewer) {
      var k = viewer.killed_by_id ? this.player(viewer.killed_by_id) : null;
      selfState = {
        player_id: viewer.player_id, name: viewer.name, country_code: viewer.country_code, status: viewer.status,
        is_host: viewer.is_host, x: viewer.x, y: viewer.y, hearts: viewer.hearts, ap: viewer.ap, range: viewer.range,
        killed_by_id: viewer.killed_by_id, killed_by_name: k ? k.name : null,
        jury_vote_target_id: Object.prototype.hasOwnProperty.call(s.jury_votes, viewer.player_id) ? s.jury_votes[viewer.player_id] : null,
      };
      notices = viewer.private_notices.slice();
    }
    return {
      game_id: s.game_id, status: s.status, state_seq: s.state_seq, grid_size: s.grid_size,
      config: JSON.parse(JSON.stringify(s.config)), players: players,
      pending_requests_count: pending.length, pending_requests: pendingViews,
      eliminations: s.eliminations.slice(), winner_id: s.winner_id,
      self_state: selfState, private_notices: notices,
      jury_member_count: jury, session_number: s.session_number,
      next_session_at: (function () { var t = self.nextSessionAt(self.clock()); return t ? new Date(t).toISOString() : null; })(),
    };
  };

  root.WP = root.WP || {};
  root.WP.Engine = Engine;
  root.WP.RuleViolation = RuleViolation;
  root.WP.rules = {
    INITIAL_HEARTS: INITIAL_HEARTS, INITIAL_RANGE: INITIAL_RANGE, MOVE_AP_COST: MOVE_AP_COST,
    ATTACK_AP_COST: ATTACK_AP_COST, GIVE_AP_COST: GIVE_AP_COST, EXTEND_RANGE_AP_COST: EXTEND_RANGE_AP_COST,
    JURY_VOTE_THRESHOLD: JURY_VOTE_THRESHOLD, JURY_BONUS_AP: JURY_BONUS_AP, SESSION_AP_GRANT: SESSION_AP_GRANT,
    MAX_PRIVATE_NOTICES: MAX_PRIVATE_NOTICES,
    computeGridSize: computeGridSize, inVicinity: inVicinity, isOrthogonalStep: isOrthogonalStep, inBounds: inBounds,
    firstBoundary: firstBoundary, dueBoundaries: dueBoundaries, nextBoundary: nextBoundary, makeConfig: makeConfig,
  };
})(typeof window !== "undefined" ? window : globalThis);

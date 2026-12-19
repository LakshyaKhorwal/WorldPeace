/* WorldPeace host session: turns the host's browser tab into the game server.
 *
 * It owns the Engine, answers every request from the players' browsers (the
 * same requests the Python server's REST API answers), sends each connected
 * player their own Fog-of-War view after every change, runs the session
 * timer, and saves the game in this browser (localStorage) so a reload or a
 * closed tab resumes where it left off. While the host tab is closed the game
 * pauses; missed sessions are caught up, in order and once each, on return.
 */
(function (root) {
  "use strict";

  var WP = root.WP;
  var SAVE_PREFIX = "worldpeace.host.";
  var CATCHUP_BATCH = 50;

  function storage() { try { return root.localStorage; } catch (e) { return null; } }

  function HostSession(engine, transport) {
    this.engine = engine;
    this.transport = transport;
    this.conns = {};          // conn.id -> { conn, token }
    this.localListeners = [];
    this.listener = null;
    this.timer = null;
    this.online = false;
    this.statusListeners = [];
  }

  HostSession.savedGames = function () {
    var out = [], ls = storage();
    if (!ls) return out;
    for (var i = 0; i < ls.length; i++) {
      var k = ls.key(i);
      if (k && k.indexOf(SAVE_PREFIX) === 0) {
        try {
          var snap = JSON.parse(ls.getItem(k));
          var host = snap.players.filter(function (p) { return p.player_id === snap.host_id; })[0];
          out.push({ game_id: snap.game_id, status: snap.status, host_id: snap.host_id, host_token: host && host.token, host_name: host && host.name });
        } catch (e) { /* skip damaged entries */ }
      }
    }
    return out;
  };

  HostSession.load = function (gameId, transport) {
    var ls = storage(), raw = ls && ls.getItem(SAVE_PREFIX + gameId);
    if (!raw) return null;
    return new HostSession(WP.Engine.fromSnapshot(JSON.parse(raw)), transport);
  };

  HostSession.forget = function (gameId) {
    var ls = storage();
    if (ls) ls.removeItem(SAVE_PREFIX + gameId);
  };

  var H = HostSession.prototype;

  H.save = function () {
    var ls = storage();
    if (!ls) return;
    try { ls.setItem(SAVE_PREFIX + this.engine.s.game_id, JSON.stringify(this.engine.exportSnapshot())); }
    catch (e) { /* storage full or blocked: the game keeps running in memory */ }
  };

  H.start = function () {
    var self = this;
    this.save();
    this.listener = this.transport.listen(this.engine.s.game_id, {
      ready: function () { self.setOnline(true); },
      error: function (err) { self.setOnline(false, err); },
      connection: function (conn) { self.attach(conn); },
    });
    this.tick();
    this.timer = root.setInterval(function () { self.tick(); }, 1000);
  };

  H.stop = function () {
    root.clearInterval(this.timer);
    if (this.listener) this.listener.close();
    this.listener = null;
    this.setOnline(false);
  };

  H.setOnline = function (on, err) {
    this.online = on;
    this.statusListeners.forEach(function (f) { f(on, err); });
  };

  H.onStatus = function (f) { this.statusListeners.push(f); };
  H.onChange = function (f) { this.localListeners.push(f); };

  // Session timer: catch up due sessions in batches, then share the result.
  H.tick = function () {
    var applied = this.engine.catchUpSessions(Date.now(), CATCHUP_BATCH), self = this;
    if (applied > 0) {
      this.changed();
      if (applied === CATCHUP_BATCH) root.setTimeout(function () { self.tick(); }, 0);
    }
  };

  H.attach = function (conn) {
    var self = this;
    this.conns[conn.id] = { conn: conn, token: null };
    conn.onMessage(function (msg) { self.onMessage(conn, msg); });
    conn.onClose(function () { delete self.conns[conn.id]; });
  };

  H.onMessage = function (conn, msg) {
    if (!msg || msg.kind !== "req") return;
    var entry = this.conns[conn.id], res;
    try {
      var data = this.handle(msg.op, msg.body || {}, msg.token || (entry && entry.token));
      if (entry && data && data.player_token) entry.token = data.player_token;
      else if (entry && msg.token) entry.token = msg.token;
      res = { kind: "res", id: msg.id, ok: true, data: data };
    } catch (e) {
      res = { kind: "res", id: msg.id, ok: false, code: e.code || "ERROR", detail: e.detail || String(e.message || e) };
    }
    conn.send(res);
    if (res.ok && msg.op !== "get" && msg.op !== "hello") this.changed();
    else if (res.ok && msg.op === "hello") this.sendView(conn.id);
  };

  // Local requests from the host's own user interface.
  H.request = function (op, body, tok) {
    var self = this;
    return new Promise(function (resolve, reject) {
      try {
        var data = self.handle(op, body || {}, tok);
        if (op !== "get") self.changed();
        resolve(data);
      } catch (e) { reject(e); }
    });
  };

  H.actor = function (tok) {
    var id = this.engine.authenticate(tok);
    if (!id) throw new WP.RuleViolation("UNAUTHORIZED", "Missing or invalid player token.");
    return id;
  };

  // The same operations as the Python server's REST API.
  H.handle = function (op, body, tok) {
    var e = this.engine, id;
    switch (op) {
      case "hello":
      case "get":
        id = tok ? e.authenticate(tok) : null;
        return { self_view: e.projectView(id || null) };
      case "join": {
        var rec = e.requestJoin(body.player_name, body.country_code);
        return { player_id: rec.player_id, player_token: rec.token, status: rec.status };
      }
      case "config":
        id = this.actor(tok);
        return { config: e.updateConfig(id, body), view: e.projectView(id) };
      case "decision":
        id = this.actor(tok);
        e.decideJoin(id, body.player_id, Boolean(body.approved));
        return { view: e.projectView(id) };
      case "start":
        id = this.actor(tok);
        return { grid_size: e.startGame(id), view: e.projectView(id) };
      case "action": {
        id = this.actor(tok);
        var out = e.applyAction(id, body);
        return { view: e.projectView(id), event: out.public_event };
      }
      case "jury":
        id = this.actor(tok);
        e.castJuryVote(id, body.candidate_id == null ? null : body.candidate_id);
        return { view: e.projectView(id) };
      default:
        throw new WP.RuleViolation("UNKNOWN_REQUEST", "Unknown request " + op + ".");
    }
  };

  H.sendView = function (connId) {
    var entry = this.conns[connId];
    if (!entry) return;
    var id = entry.token ? this.engine.authenticate(entry.token) : null;
    entry.conn.send({ kind: "state", view: this.engine.projectView(id || null) });
  };

  H.changed = function () {
    var self = this;
    this.save();
    Object.keys(this.conns).forEach(function (k) { self.sendView(k); });
    this.localListeners.forEach(function (f) { f(); });
  };

  WP.HostSession = HostSession;
})(typeof window !== "undefined" ? window : globalThis);

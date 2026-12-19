/* WorldPeace networking for the browser-hosted version.
 *
 * Two interchangeable transports with the same small interface:
 *
 *   PeerTransport  - real play between different computers. WebRTC data
 *                    channels through PeerJS (https://peerjs.com, MIT). The
 *                    free PeerJS cloud service only introduces the browsers
 *                    to each other; game messages then go directly between
 *                    the host's browser and each player's browser.
 *   LocalTransport - tabs of the same browser on one computer, through the
 *                    BroadcastChannel API. Needs no internet; used for local
 *                    play-testing and the automated tests (add ?net=local).
 *
 * Host side:   listen(gameId, handlers) -> { close() }
 *              handlers: ready(), connection(conn), error(err)
 * Player side: connect(gameId, handlers) -> conn
 *              handlers: open(), message(msg), close(), error(err)
 * conn: { id, send(obj), close(), onMessage(fn), onClose(fn) }
 */
(function (root) {
  "use strict";

  var PEER_PREFIX = "worldpeace-v1-";

  function makeConn(id, sendFn, closeFn) {
    var msgFns = [], closeFns = [], closed = false;
    return {
      id: id,
      send: function (obj) { if (!closed) sendFn(obj); },
      close: function () { if (!closed) { closed = true; closeFn(); closeFns.forEach(function (f) { f(); }); } },
      onMessage: function (f) { msgFns.push(f); },
      onClose: function (f) { closeFns.push(f); },
      _deliver: function (m) { if (!closed) msgFns.forEach(function (f) { f(m); }); },
      _closed: function () { if (!closed) { closed = true; closeFns.forEach(function (f) { f(); }); } },
    };
  }

  // ------------------------------------------------------------ PeerJS
  var PeerTransport = {
    name: "peer",
    available: function () { return typeof root.Peer === "function"; },

    listen: function (gameId, h) {
      var peer = null, stopped = false, retryTimer = null;
      function open() {
        peer = new root.Peer(PEER_PREFIX + gameId);
        peer.on("open", function () { h.ready && h.ready(); });
        peer.on("connection", function (dc) {
          var conn = makeConn(dc.peer + ":" + dc.connectionId, function (o) { dc.send(o); }, function () { dc.close(); });
          dc.on("open", function () { h.connection(conn); });
          dc.on("data", function (d) { conn._deliver(d); });
          dc.on("close", function () { conn._closed(); });
          dc.on("error", function () { conn._closed(); });
        });
        peer.on("disconnected", function () {
          // Lost the introduction service only; existing players stay connected.
          if (!stopped && peer && !peer.destroyed) { try { peer.reconnect(); } catch (e) { /* retried below */ } }
        });
        peer.on("error", function (err) {
          if (stopped) return;
          // After a reload the old registration can linger briefly: retry.
          if (err && (err.type === "unavailable-id" || err.type === "network" || err.type === "server-error" || err.type === "socket-error")) {
            h.error && h.error(err);
            try { peer.destroy(); } catch (e) { /* ignore */ }
            retryTimer = root.setTimeout(open, 3000);
            return;
          }
          h.error && h.error(err);
        });
      }
      open();
      return { close: function () { stopped = true; root.clearTimeout(retryTimer); if (peer) peer.destroy(); } };
    },

    connect: function (gameId, h) {
      var peer = new root.Peer(), conn = null;
      conn = makeConn("host", function (o) { if (conn._dc) conn._dc.send(o); }, function () { peer.destroy(); });
      peer.on("open", function () {
        var dc = peer.connect(PEER_PREFIX + gameId, { reliable: true, serialization: "json" });
        conn._dc = dc;
        dc.on("open", function () { h.open && h.open(); });
        dc.on("data", function (d) { conn._deliver(d); });
        dc.on("close", function () { conn._closed(); peer.destroy(); });
        dc.on("error", function () { conn._closed(); peer.destroy(); });
      });
      peer.on("error", function (err) {
        h.error && h.error(err);
        conn._closed();
        try { peer.destroy(); } catch (e) { /* ignore */ }
      });
      return conn;
    },
  };

  // ---------------------------------------------- BroadcastChannel (local)
  function rid() { return Math.random().toString(36).slice(2, 10); }

  var LocalTransport = {
    name: "local",
    available: function () { return typeof root.BroadcastChannel === "function"; },

    listen: function (gameId, h) {
      var ch = new root.BroadcastChannel("worldpeace-local-" + gameId), conns = {};
      ch.onmessage = function (ev) {
        var m = ev.data || {};
        if (m.to !== "host") return;
        if (m.t === "open") {
          var c = makeConn(m.from, function (o) { ch.postMessage({ to: m.from, t: "data", d: o }); }, function () {
            ch.postMessage({ to: m.from, t: "close" });
            delete conns[m.from];
          });
          conns[m.from] = c;
          ch.postMessage({ to: m.from, t: "accept" });
          h.connection(c);
        } else if (m.t === "data" && conns[m.from]) {
          conns[m.from]._deliver(m.d);
        } else if (m.t === "close" && conns[m.from]) {
          conns[m.from]._closed();
          delete conns[m.from];
        }
      };
      ch.postMessage({ to: "*", t: "host-up" });
      root.setTimeout(function () { h.ready && h.ready(); }, 0);
      // Tell open tabs when this host tab goes away.
      root.addEventListener("pagehide", function () { ch.postMessage({ to: "*", t: "host-down" }); });
      return {
        close: function () {
          Object.keys(conns).forEach(function (k) { conns[k].close(); });
          ch.postMessage({ to: "*", t: "host-down" });
          ch.close();
        },
      };
    },

    connect: function (gameId, h) {
      var me = rid(), ch = new root.BroadcastChannel("worldpeace-local-" + gameId), accepted = false, timer;
      var conn = makeConn("host", function (o) { ch.postMessage({ to: "host", from: me, t: "data", d: o }); }, function () {
        ch.postMessage({ to: "host", from: me, t: "close" });
        root.clearTimeout(timer);
        ch.close();
      });
      ch.onmessage = function (ev) {
        var m = ev.data || {};
        if (m.to === me && m.t === "accept") { accepted = true; root.clearTimeout(timer); h.open && h.open(); }
        else if (m.to === me && m.t === "data") conn._deliver(m.d);
        else if ((m.to === me && m.t === "close") || (m.to === "*" && m.t === "host-down" && accepted)) {
          conn._closed(); ch.close();
        }
      };
      ch.postMessage({ to: "host", from: me, t: "open" });
      timer = root.setTimeout(function () {
        if (!accepted) { h.error && h.error({ type: "peer-unavailable" }); conn._closed(); ch.close(); }
      }, 4000);
      return conn;
    },
  };

  function pick() {
    var params = new root.URLSearchParams(root.location.search);
    if (params.get("net") === "local" || !PeerTransport.available()) return LocalTransport;
    return PeerTransport;
  }

  root.WP = root.WP || {};
  root.WP.net = { PeerTransport: PeerTransport, LocalTransport: LocalTransport, pick: pick, PEER_PREFIX: PEER_PREFIX };
})(typeof window !== "undefined" ? window : globalThis);

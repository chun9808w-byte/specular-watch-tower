"use strict";

// Preview pixels and drawing metadata travel in one response. Only a decoded
// image's matching metadata is drawn; SVG keeps annotations out of JPEG pixels.
(() => {
  const MAX_BYTES = 32768;
  const MAX_HEADER = Math.ceil(MAX_BYTES / 3) * 4;
  const NS = "http://www.w3.org/2000/svg";
  const colors = {AUTHORIZED: "#20c975", PENDING: "#ffd253", UNAUTHORIZED: "#ff5757"};
  const finite = (value) => typeof value === "number" && Number.isFinite(value);
  const integer = (value) => Number.isSafeInteger(value) && value >= 0;
  const text = (value, limit = 80) => typeof value === "string"
    ? value.replace(/[\u0000-\u001f\u007f]/g, " ").slice(0, limit) : "";
  const clamp = (value, maximum) => Math.max(0, Math.min(maximum, value));

  function box(value, width, height) {
    if (!Array.isArray(value) || value.length !== 4 || !value.every(finite)) return null;
    const result = [clamp(value[0], width), clamp(value[1], height), clamp(value[2], width), clamp(value[3], height)];
    return result[0] < result[2] && result[1] < result[3] ? result : null;
  }

  function polygon(value) {
    if (!Array.isArray(value) || value.length < 3 || value.length > 32) return null;
    return value.every((point) => Array.isArray(point) && point.length === 2
      && point.every((n) => finite(n) && n >= 0 && n <= 1)) ? value.map((point) => [...point]) : null;
  }

  function normalize(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)
      || !integer(value.width) || value.width < 1 || value.width > 16384
      || !integer(value.height) || value.height < 1 || value.height > 16384
      || !integer(value.sequence) || !integer(value.epoch)
      || typeof value.token !== "string" || !/^[A-Za-z0-9_.:-]{1,160}$/.test(value.token)) return null;
    const lists = [value.faces ?? [], value.human_boxes ?? [], value.zones ?? []];
    if (!lists.every(Array.isArray) || lists[0].length > 64 || lists[1].length > 64 || lists[2].length > 20) return null;
    const faces = [];
    for (const face of lists[0]) {
      if (!face || typeof face !== "object" || typeof face.status !== "string" || !Object.hasOwn(colors, face.status)) continue;
      const bbox = box(face.bbox, value.width, value.height);
      if (!bbox) continue;
      const tracking_kind = face.tracking_kind === "body" ? "body" : "face";
      const body_master = tracking_kind === "body" && typeof face.face_locked === "boolean";
      // Identity lock and access permission are separate decisions. Never infer
      // a body lock from a name, access status, or a stale legacy flag.
      const face_locked = body_master && face.face_locked && face.recognition_status === "RECOGNIZED";
      const face_bbox = tracking_kind === "body" ? box(face.face_bbox, value.width, value.height) : null;
      faces.push({bbox, status: body_master ? (face_locked ? "AUTHORIZED" : "UNAUTHORIZED")
        : face.access_allowed === false ? "UNAUTHORIZED" : face.appearance_pending === true ? "PENDING" : face.status,
        identity: body_master && !face_locked ? "" : text(face.identity),
        display_name: body_master && !face_locked ? "" : text(face.display_name || face.name),
        body_master, face_locked,
        access_allowed: face.access_allowed, recognition_locked: body_master ? face_locked : face.recognition_locked === true,
        session_relinked: face.session_relinked === true,
        tracking_kind, face_visible: !face_locked && face.face_visible === true,
        face_bbox: !face_locked && face_bbox && face_bbox[0] >= bbox[0] && face_bbox[1] >= bbox[1]
          && face_bbox[2] <= bbox[2] && face_bbox[3] <= bbox[3] ? face_bbox : null,
        appearance_pending: face.appearance_pending === true,
        track_id: integer(face.track_id) ? face.track_id : null,
        samples: integer(face.samples) ? face.samples : 0});
    }
    const human_boxes = lists[1].flatMap((body) => {
      const bbox = box(body?.bbox, value.width, value.height);
      return bbox ? [{bbox, status: typeof body.status === "string" && Object.hasOwn(colors, body.status) ? body.status : "PENDING"}] : [];
    });
    const zones = lists[2].flatMap((zone) => {
      const points = polygon(zone?.polygon);
      return points && zone.enabled !== false ? [{name: text(zone.name), polygon: points}] : [];
    });
    return {token: value.token, sequence: value.sequence, epoch: value.epoch,
      session_id: text(value.session_id, 160), width: value.width, height: value.height,
      faces, human_boxes, zones, roi: polygon(value.roi) || []};
  }

  function decodeHeader(header, expectedToken = null) {
    if (typeof header !== "string" || !header || header.length > MAX_HEADER
      || header.length % 4 || !/^[A-Za-z0-9+/]+={0,2}$/.test(header)) return null;
    try {
      const binary = atob(header);
      if (binary.length > MAX_BYTES) return null;
      const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
      const data = normalize(JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(bytes)));
      return data && (expectedToken === null || data.token === expectedToken) ? data : null;
    } catch { return null; }
  }

  function isNewer(candidate, previous) {
    if (!candidate) return true; // Raw previews remain available without annotations.
    if (!previous || candidate.session_id !== previous.session_id) return true;
    if (candidate.epoch !== previous.epoch) return candidate.epoch > previous.epoch;
    return candidate.sequence > previous.sequence;
  }

  function label(face) {
    const prefix = face.track_id === null ? "" : `#${face.track_id} `;
    if (face.body_master) {
      if (!face.face_locked) return `${prefix}Unknown${face.access_allowed === false ? " · Access denied" : ""}`;
      return `${prefix}${face.display_name || face.identity || "Recognized"}${face.access_allowed === false ? " · Access denied" : ""}`;
    }
    if (face.status === "AUTHORIZED") {
      const name = face.display_name || face.identity || "Recognized";
      return `${prefix}${name}${face.tracking_kind === "body" && face.recognition_locked
        ? " · Verified · body tracking" : face.session_relinked ? " · Session linked" : face.recognition_locked ? " · Verified · tracking" : ""}`;
    }
    return `${prefix}${face.status === "UNAUTHORIZED"
      ? face.access_allowed === false ? "Access denied" : "Unrecognized · review"
      : face.appearance_pending ? "Appearance match · face needed"
        : face.tracking_kind === "body" && !face.face_visible ? "Face needed" : "Verifying"}`;
  }

  function clear(svg) {
    svg.replaceChildren();
    svg.setAttribute("hidden", "");
    svg.hidden = true;
    svg.removeAttribute("viewBox");
  }

  function draw(svg, data) {
    clear(svg);
    if (!data) return;
    svg.setAttribute("viewBox", `0 0 ${data.width} ${data.height}`);
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    const fontSize = Math.max(12, data.width / 52);
    const add = (tag, attributes, content = null) => {
      const node = document.createElementNS(NS, tag);
      for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
      if (content !== null) node.textContent = content;
      svg.append(node);
      return node;
    };
    const line = {fill: "none", "stroke-width": 1.5, "vector-effect": "non-scaling-stroke"};
    const addPolygon = (points, stroke, name = "") => {
      add("polygon", {...line, stroke, points: points.map(([x, y]) => `${x * data.width},${y * data.height}`).join(" ")});
      if (name) add("text", {x: points[0][0] * data.width + 4, y: Math.max(fontSize, points[0][1] * data.height - 4), fill: stroke, "font-size": fontSize}, name);
    };
    if (data.roi.length) addPolygon(data.roi, "#70c8ff");
    for (const zone of data.zones) addPolygon(zone.polygon, "#ff9476", zone.name);
    for (const body of data.human_boxes) {
      const [x1, y1, x2, y2] = body.bbox;
      add("rect", {...line, x: x1, y: y1, width: x2 - x1, height: y2 - y1,
        stroke: colors[body.status], "stroke-dasharray": "5 4", opacity: .75});
    }
    for (const face of data.faces) {
      const [x1, y1, x2, y2] = face.bbox;
      const color = colors[face.status];
      add("rect", {...line, x: x1, y: y1, width: x2 - x1, height: y2 - y1, stroke: color});
      if (face.tracking_kind === "body" && face.face_visible && face.face_bbox) {
        const [fx1, fy1, fx2, fy2] = face.face_bbox;
        add("rect", {...line, x: fx1, y: fy1, width: fx2 - fx1, height: fy2 - fy1,
          stroke: color, "stroke-dasharray": "3 3", opacity: .7});
      }
      add("text", {x: x1 + 2, y: Math.max(fontSize + 2, y1 - 5), fill: color,
        "font-size": fontSize, "font-weight": 600, stroke: "#10241e", "stroke-width": 2,
        "paint-order": "stroke", "stroke-linejoin": "round"}, label(face));
    }
    svg.removeAttribute("hidden");
    svg.hidden = false;
  }

  window.previewOverlays = {decodeHeader, normalize, isNewer, draw, clear, label};
})();

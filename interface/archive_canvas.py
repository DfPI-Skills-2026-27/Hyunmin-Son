"""
Archive 페이지 왼쪽: 어두운 무한 캔버스 (st.components.v2, 양방향)
- 검정 #0A0A0A 바탕 + 40px 옅은 격자 #1C1C1C, 조각 카드(썸네일 + Mono 번호/날짜)를 흩어 놓음
- 드래그 = 이동, 휠 = 커서 쪽으로 확대/축소, 왼쪽 아래 − / + / Fit
- 카드를 누르면 Python 으로 "pick" (조각 폴더 이름), 빈 곳을 누르면 "__none__" (선택 해제)
- 보는 위치/배율은 브라우저(localStorage)에 기억 → 다른 페이지 갔다 와도 그대로
"""
import streamlit as st

NONE = "__none__"

CSS = """
.gsa {position: relative; height: var(--gsa-h, calc(100vh - 69px)); background: #0A0A0A; overflow: hidden;
  user-select: none; -webkit-user-select: none; font-family: Inter, system-ui, sans-serif;}
.vp {position: absolute; inset: 0; cursor: grab; touch-action: none; background-color: #0A0A0A;
  background-image: linear-gradient(#1C1C1C 1px, transparent 1px), linear-gradient(90deg, #1C1C1C 1px, transparent 1px);}
.vp.dragging {cursor: grabbing;}
.world {position: absolute; left: 0; top: 0; transform-origin: 0 0; will-change: transform;}
.card {position: absolute; width: 240px; cursor: pointer; transition: transform 200ms ease;}
.card:hover {transform: scale(1.04);}
.vp.dragging .card:hover {transform: none;}
.card img {display: block; width: 240px; height: 180px; object-fit: cover; border-radius: 12px; background: #000;
  border: 1.5px solid #1C1C1C; box-sizing: border-box; pointer-events: none;
  transition: border-color 200ms ease, box-shadow 200ms ease;}
.card:hover img {border-color: #3A3A3C;}
.card.sel img {border-color: #FFFFFF; box-shadow: 0 0 0 1px #FFFFFF, 0 12px 40px rgba(0,0,0,.6);}
.meta {display: flex; justify-content: space-between; margin-top: 10px; pointer-events: none;
  font: 500 11px/1 var(--gs-mono, 'JetBrains Mono', monospace); letter-spacing: .06em; text-transform: uppercase; color: #6E6E73;}
.meta b {font-weight: 500; color: #AEAEB2;}
.card.sel .meta b {color: #FFFFFF;}
.label {position: absolute; pointer-events: none; font: 500 11px/1 var(--gs-mono, 'JetBrains Mono', monospace);
  letter-spacing: .08em; text-transform: uppercase; color: #6E6E73;}
.tl, .br {padding: 7px 12px; border-radius: 999px; background: rgba(10,10,10,.72);
  backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);}     /* 카드 위에 겹쳐도 읽히게 */
.tl {left: 18px; top: 18px;}
.br {right: 18px; bottom: 28px;}
.ctrl {position: absolute; left: 24px; bottom: 24px; display: flex; align-items: center; gap: 2px; padding: 4px;
  background: rgba(28,28,30,.85); border: 1px solid #2C2C2E; border-radius: 999px;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);}
.ctrl button {height: 32px; min-width: 32px; padding: 0 10px; border: 0; border-radius: 999px; background: transparent;
  color: #EDEDED; font: 400 17px/1 Inter, system-ui, sans-serif; cursor: pointer; transition: background 200ms ease;}
.ctrl button:hover {background: #2C2C2E;}
.ctrl .fit {font: 500 11px/1 var(--gs-mono, 'JetBrains Mono', monospace); letter-spacing: .06em; text-transform: uppercase;}
.pct {min-width: 44px; text-align: center; font: 500 11px/1 var(--gs-mono, 'JetBrains Mono', monospace); color: #8E8E93;}
.empty {position: absolute; inset: 0; display: none; align-items: center; justify-content: center; pointer-events: none;
  font: 500 12px/1.6 var(--gs-mono, 'JetBrains Mono', monospace); letter-spacing: .08em; text-transform: uppercase;
  color: #6E6E73; text-align: center;}
.gsa.is-empty .empty {display: flex;}
.gsa.is-empty .ctrl, .gsa.is-empty .br {display: none;}
"""

JS = r"""
const KEY = 'gs-archive-view';
const CW = 240, CH = 208, GX = 72, GY = 92;          // 카드 크기 / 사이 간격 (px, 배율 1 기준)

function hash(s) { let h = 2166136261; for (const c of s) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

function setup(root) {
  const vp = root.querySelector('.vp'), world = root.querySelector('.world');
  const st = root._st = {x: 0, y: 0, z: 1, fitted: false};
  try {                                               // 지난번 보던 위치
    const s = JSON.parse(localStorage.getItem(KEY) || 'null');
    if (s && isFinite(s.x) && isFinite(s.y) && isFinite(s.z)) { Object.assign(st, s); st.fitted = true; }
  } catch (e) {}
  const apply = () => {
    world.style.transform = `translate(${st.x}px, ${st.y}px) scale(${st.z})`;
    const g = 40 * st.z;
    vp.style.backgroundSize = `${g}px ${g}px`;
    vp.style.backgroundPosition = `${st.x}px ${st.y}px`;
    root.querySelector('.pct').textContent = Math.round(st.z * 100) + '%';
    clearTimeout(st.saveT);
    st.saveT = setTimeout(() => { try { localStorage.setItem(KEY, JSON.stringify({x: st.x, y: st.y, z: st.z})); } catch (e) {} }, 250);
  };
  const zoomAt = (f, cx, cy) => {
    const z = clamp(st.z * f, 0.15, 3), k = z / st.z;
    st.x = cx - (cx - st.x) * k; st.y = cy - (cy - st.y) * k; st.z = z; apply();
  };
  const fit = () => {                                 // Fit 버튼: 전체가 한눈에 보이게 (최대 100%)
    const W = vp.clientWidth, H = vp.clientHeight, b = root._bounds;
    if (!W || !H || !b) return false;
    st.z = clamp(Math.min(1, (W - 120) / b.w, (H - 170) / b.h), 0.15, 1);
    st.x = (W - b.w * st.z) / 2; st.y = Math.max(70, (H - b.h * st.z) / 2 - 10);
    apply(); return true;
  };
  const home = () => {                                // 처음 보기: 최신 조각 3열이 화면 폭에 맞게 (나머지는 끌어서)
    const W = vp.clientWidth, H = vp.clientHeight;
    if (!W || !H || !root._bounds) return false;
    st.z = clamp((W - 120) / (3 * CW + 2 * GX), 0.4, 1);
    st.x = 60; st.y = 84;
    apply(); return true;
  };
  root._apply = apply; root._fit = fit; root._home = home;

  vp.addEventListener('wheel', (e) => {
    e.preventDefault();
    const r = vp.getBoundingClientRect();
    zoomAt(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), e.clientX - r.left, e.clientY - r.top);
  }, {passive: false});

  let drag = null;                                    // 드래그 = 이동, 거의 안 움직였으면 = 클릭
  vp.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    drag = {sx: e.clientX, sy: e.clientY, x: st.x, y: st.y, moved: false, card: e.target.closest('.card')};
    vp.setPointerCapture(e.pointerId);
  });
  vp.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.sx, dy = e.clientY - drag.sy;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true; vp.classList.add('dragging');
    st.x = drag.x + dx; st.y = drag.y + dy; apply();
  });
  vp.addEventListener('pointerup', () => {
    if (!drag) return;
    const d = drag; drag = null; vp.classList.remove('dragging');
    if (d.moved) return;
    if (d.card) { if (d.card.dataset.id !== root._sel) root._set('pick', d.card.dataset.id); }
    else if (root._sel) root._set('pick', '__none__');
  });
  vp.addEventListener('pointercancel', () => { drag = null; vp.classList.remove('dragging'); });

  root.querySelector('.ctrl').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.z === 'fit') { fit(); return; }
    zoomAt(b.dataset.z === '+' ? 1.25 : 0.8, vp.clientWidth / 2, vp.clientHeight / 2);
  });
}

function build(root, items) {                         // 카드 배치: 격자 + 열마다 살짝 엇갈림 + 이름으로 정한 흔들림
  const world = root.querySelector('.world');
  world.textContent = '';
  const cols = Math.max(3, Math.ceil(Math.sqrt(items.length * 1.2)));
  let w = 0, h = 0;
  items.forEach((it, i) => {
    const c = i % cols, r = Math.floor(i / cols), hv = hash(it.id);
    const x = c * (CW + GX) + ((hv % 37) - 18);
    const y = r * (CH + GY) + (c % 2 ? 46 : 0) + (((hv >>> 8) % 45) - 22);
    const card = document.createElement('div');
    card.className = 'card'; card.dataset.id = it.id;
    card.style.left = x + 'px'; card.style.top = y + 'px';
    const img = document.createElement('img');
    img.draggable = false; img.alt = ''; if (it.thumb) img.src = 'data:image/jpeg;base64,' + it.thumb;
    const meta = document.createElement('div'); meta.className = 'meta';
    const id = document.createElement('b'); id.textContent = it.label;
    const date = document.createElement('span'); date.textContent = it.date;
    meta.append(id, date); card.append(img, meta); world.append(card);
    w = Math.max(w, x + CW); h = Math.max(h, y + CH);
  });
  root._bounds = {w, h};
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const d = data || {};
  let root = parentElement.querySelector('.gsa');
  if (!root) {
    root = document.createElement('div');
    root.className = 'gsa';
    root.innerHTML = `
      <div class="vp"><div class="world"></div></div>
      <div class="label tl"></div>
      <div class="ctrl"><button data-z="-" title="Zoom out">−</button><span class="pct">100%</span>
        <button data-z="+" title="Zoom in">+</button><button data-z="fit" class="fit" title="Show all">Fit</button></div>
      <div class="label br">Drag to move · Scroll to zoom</div>
      <div class="empty"></div>`;
    parentElement.appendChild(root);
    setup(root);
  }
  root._set = setTriggerValue;
  const items = d.items || [];
  const sig = items.map((i) => i.id + (i.thumb ? i.thumb.length : 0)).join(',');
  if (sig !== root._sig) { root._sig = sig; build(root, items); }
  root._sel = d.selected || null;
  root.querySelectorAll('.card').forEach((c) => c.classList.toggle('sel', c.dataset.id === root._sel));
  root.querySelector('.tl').textContent = d.label || '';
  root.querySelector('.empty').textContent = d.empty || '';
  root.classList.toggle('is-empty', items.length === 0);
  const st = root._st;
  if (!st.fitted && items.length) {                   // 처음 한 번 (크기가 정해진 뒤)
    const tryFit = (n) => { if (root._home()) st.fitted = true; else if (n > 0) requestAnimationFrame(() => tryFit(n - 1)); };
    tryFit(30);
  }
  root._apply();
}
"""

_COMPONENT = st.components.v2.component("gs_archive_canvas", html="", css=CSS, js=JS)


def archive_canvas(items, selected, label, empty, key, on_pick):
    """
    items = [{"id": 폴더 이름, "thumb": base64 jpg, "label": "#026", "date": "05.12 23:22"}] (최신 먼저)
    selected = 선택된 조각 id (흰 테두리) / on_pick = 카드를 누르면 불림 (값은 st.session_state[key])
    """
    return _COMPONENT(key=key, data={"items": items, "selected": selected, "label": label, "empty": empty},
                      on_pick_change=on_pick)


def picked(key):
    """콜백 안에서: 방금 누른 카드 id (빈 곳이면 NONE)"""
    v = st.session_state.get(key)
    if v is None:
        return None
    return v.get("pick") if hasattr(v, "get") else getattr(v, "pick", None)

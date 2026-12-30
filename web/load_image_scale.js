// Presentation only. Keep both original widgets, sockets and serialized values.
import { app } from "../../scripts/app.js";

const TYPE = "SDMLX_LoadImageScale";
const GAP = 44;
const isScale = node => (node.comfyClass || node.type) === TYPE;
const modern = () => app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled");
const installed = new WeakMap();

function install(node) {
  if (!isScale(node)) return;
  const mp = node.widgets?.find(w => w.name === "scale_to_mp");
  const original = node.widgets?.find(w => w.name === "original_size");
  if (!mp || !original || installed.has(node)) return;
  mp.label = "Scale to MP";
  original.label = "Original size";
  const {drawWidget, onClick, onDrag} = mp;
  const linked = () => node.inputs?.some(i => ["scale_to_mp", "original_size"].includes(i.name) && i.link != null);
  const refresh = () => {
    const compact = !modern() && !linked() && node.size[0] >= 238 && !mp.hidden;
    if (original.hidden !== compact) original.hidden = compact;
  };
  installed.set(node, refresh);
  for (const method of ["onResize", "onConnectionsChange", "onConfigure"]) {
    const previous = node[method];
    node[method] = function(...args) {
      const result = previous?.apply(this, args);
      refresh();
      return result;
    };
  }
  refresh();
  mp.drawWidget = function(ctx, options) {
    if (!original.hidden) return drawWidget.call(this, ctx, options);
    const {width} = options;
    drawWidget.call(this, ctx, {...options, width: width - GAP});
    const x = width - 49, y = this.y + this.height / 2;
    ctx.save();
    ctx.fillStyle = original.value ? "#626269" : "#2684ed";
    ctx.beginPath(); ctx.roundRect(x, y - 9, 36, 18, 9); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.beginPath(); ctx.arc(x + (original.value ? 9 : 27), y, 7, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  };
  const x = args => args.e.canvasX - node.pos[0];
  const edge = () => (mp.width || node.size[0]) - GAP;
  mp.onClick = function(args) {
    if (original.hidden) {
      if (x(args) >= edge() - 7) return original.setValue(!original.value, args);
      if (x(args) > edge() - 40) return this.incrementValue(args);
    }
    return onClick.call(this, args);
  };
  mp.onDrag = function(args) {
    if (!original.hidden || x(args) <= edge() - 40) return onDrag.call(this, args);
  };
}

// Nodes 2 uses a CSS subgrid. The native control still handles changes, undo,
// links and workflow reload. Only the displayed switch reverses original_size.
const style = `
  .cs-scale-switch { display:none; align-items:center; width:36px; height:20px; border:0;
    background:var(--color-border,#626269); padding:2px; border-radius:12px; cursor:pointer }
  .cs-scale-switch::before { content:""; width:16px; height:16px; background:white;
    border-radius:50%; transition:transform .1s }
  .cs-scale-switch[aria-checked=true] { background:var(--color-primary,#2684ed) }
  .cs-scale-switch[aria-checked=true]::before { transform:translateX(16px) }
  .cs-scale-switch:disabled { opacity:.5; cursor:default }
  .lg-node-widgets:has(.cs-scale-switch) { container:cs-scale / inline-size }
  @container cs-scale (min-width: 240px) {
    .lg-node-widgets > div:has(> [data-widget-name="scale_to_mp"] [role=spinbutton]):has(+ div .cs-scale-switch) {
      grid-row:2 !important; margin-right:56px;
    }
    .lg-node-widgets > div:has(> [data-widget-name="scale_to_mp"] [role=spinbutton]) + div:has(.cs-scale-switch) {
      grid-row:2 !important; justify-self:end; width:52px; grid-template-columns:12px 0 40px;
    }
    .lg-node-widgets > div:has(> [data-widget-name="scale_to_mp"] [role=spinbutton]) + div:has(.cs-scale-switch) {
      & [data-testid="widget-layout-field-label"] + div { grid-column:2 }
      & .cs-scale-switch { display:flex; align-self:center; translate:-6px 2px }
      & button:has(+ .cs-scale-switch), & [data-testid="widget-layout-field-label"] { display:none }
    }

  }
`;
const selector = '[node-type="SDMLX_LoadImageScale"] button[role="switch"]:not(.cs-scale-switch)';
function decorate(button) {
  if (button.nextElementSibling?.classList.contains("cs-scale-switch")) return;
  const control = document.createElement("button");
  control.type = "button";
  control.className = "cs-scale-switch";
  control.setAttribute("role", "switch");
  control.setAttribute("aria-label", "Scale to MP");
  const sync = () => {
    const on = button.getAttribute("aria-checked") === "false";
    control.setAttribute("aria-checked", String(on));
    control.title = on ? "Scale to MP · On" : "Scale to MP · Off (original size)";
    control.disabled = button.disabled || button.getAttribute("aria-readonly") === "true";
  };
  control.onclick = event => { event.stopPropagation(); button.click(); };
  button.after(control);
  sync();
  new MutationObserver(sync).observe(button, {attributes:true, attributeFilter:["aria-checked","aria-readonly","disabled"]});
}
app.registerExtension({
  name:"ComfySwift.ImageScale",
  nodeCreated:install, loadedGraphNode:install,
  setup() {
    const sheet = document.createElement("style");
    sheet.textContent = style;
    document.head.append(sheet);
    app.ui.settings.addEventListener("Comfy.VueNodes.Enabled.change", () => {
      for (const node of app.graph?._nodes ?? []) installed.get(node)?.();
    });
    for (const b of document.querySelectorAll(selector)) decorate(b);
    new MutationObserver(records => {
      for (const r of records) for (const el of r.addedNodes) {
        if (el.nodeType !== 1) continue;
        if (el.matches(selector)) decorate(el);
        for (const b of el.querySelectorAll(selector)) decorate(b);
      }
    }).observe(document.body, {subtree:true, childList:true});
  }
});

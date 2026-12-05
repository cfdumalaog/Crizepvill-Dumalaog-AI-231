from __future__ import annotations


DUME_INDEX_HTML = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
<title>DU-ME 4 · Voice workspace</title>
  <style>
    :root { color-scheme: dark; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; --bg:#111214; --panel:#181a1e; --panel2:#202329; --line:#30343c; --muted:#8e96a3; --text:#f2f4f7; --blue:#7bb8ff; --violet:#a78bfa; --green:#41d392; --amber:#f2b84b; --red:#f57882; }
    * { box-sizing: border-box; }
    body { margin:0; min-width:320px; height:100vh; overflow:hidden; background:var(--bg); color:var(--text); }
    button, textarea, input { font:inherit; }
    button { color:inherit; }
    .app { display:grid; grid-template-columns:220px minmax(320px,1fr) minmax(360px,470px); width:100%; height:100vh; }
    .sidebar { display:flex; flex-direction:column; gap:18px; padding:18px 13px; background:#0d0e10; border-right:1px solid var(--line); }
    .brand-row { display:flex; align-items:center; gap:10px; padding:0 9px 10px; }
    .brand-mark { display:grid; place-items:center; width:30px; height:30px; border:1px solid #4d79a8; border-radius:10px; background:linear-gradient(135deg,#b6e0ff,#4f79ff); color:#07121d; font-weight:900; box-shadow:0 0 22px rgba(98,163,255,.28); }
    .brand { letter-spacing:.13em; font-size:13px; font-weight:800; }
    .subbrand { margin-top:2px; color:#718095; font-size:9px; letter-spacing:.08em; }
    .new-chat { display:flex; align-items:center; gap:9px; width:100%; padding:10px 12px; border:1px solid #3a414c; border-radius:10px; background:#1a1d22; cursor:pointer; text-align:left; }
    .new-chat:hover, .nav-item:hover { background:#282d35; }
    .service-restart { width:100%; padding:8px 12px; border:1px solid #4c3941; border-radius:9px; background:#21191d; color:#e7aab2; cursor:pointer; text-align:left; font-size:10px; }
    .service-restart:hover { background:#332127; border-color:#a85c6b; color:#ffd7dc; }
    .service-restart:disabled { opacity:.55; cursor:wait; }
    .plus { color:var(--blue); font-size:20px; line-height:14px; }
    .section-label { margin:5px 8px 6px; color:#66717f; font-size:10px; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
    .nav { display:grid; gap:3px; }
    .nav-item { display:flex; align-items:center; gap:10px; width:100%; padding:9px 10px; border:0; border-radius:8px; background:transparent; color:#b9c0ca; font-size:13px; cursor:pointer; text-align:left; }
    .nav-item.active { background:#292e37; color:#fff; }
    .nav-item:focus-visible { outline:1px solid var(--blue); outline-offset:1px; }
    .nav-icon { width:18px; color:#8090a5; text-align:center; }
    .project-card { margin-top:auto; padding:12px; border:1px solid #2d3440; border-radius:10px; background:#15171b; }
    .project-title { color:#d9dee7; font-size:12px; font-weight:700; }
    .project-path { margin-top:5px; overflow:hidden; color:#778291; font:10px ui-monospace,SFMono-Regular,Consolas,monospace; text-overflow:ellipsis; white-space:nowrap; }
    .runtime { display:flex; align-items:center; gap:7px; margin-top:12px; color:#83909f; font-size:10px; }
    .dot { width:7px; height:7px; border-radius:50%; background:var(--green); box-shadow:0 0 0 3px rgba(65,211,146,.12); }
    .stage { position:relative; display:flex; flex-direction:column; min-width:0; border-right:1px solid var(--line); background:radial-gradient(circle at 50% 46%,rgba(52,64,91,.21),transparent 44%),#14161a; }
    .topbar { display:flex; align-items:center; justify-content:space-between; min-height:58px; padding:0 20px; border-bottom:1px solid var(--line); background:rgba(17,18,20,.78); }
    .breadcrumbs { display:flex; align-items:center; gap:9px; color:#7f8a9a; font-size:13px; }
    .breadcrumbs strong { color:#eef1f5; font-weight:650; }
    .model-pill { display:flex; align-items:center; gap:7px; padding:6px 9px; border:1px solid #343b47; border-radius:8px; color:#aeb7c4; font-size:10px; }
    .topbar-actions { display:flex; align-items:center; gap:7px; }
    .permission-control { display:flex; align-items:center; gap:5px; color:#8794a4; font-size:9px; }
    .permission-control select { max-width:104px; padding:5px 6px; border:1px solid #343d49; border-radius:7px; background:#171b21; color:#cbd7e6; font-size:9px; }
    .layers-toggle { padding:6px 9px; border:1px solid #3a4657; border-radius:8px; background:#1b222b; color:#b9c9de; cursor:pointer; font-size:10px; }
    .layers-toggle:hover { border-color:#6c91bd; background:#263241; color:#fff; }
    .layers-panel { position:absolute; z-index:20; top:66px; right:18px; width:min(360px,calc(100% - 36px)); padding:13px; border:1px solid #3a4657; border-radius:12px; background:rgba(20,24,30,.98); box-shadow:0 20px 60px rgba(0,0,0,.45); }
    .layers-panel[hidden] { display:none; }
    .layers-head { display:flex; align-items:center; justify-content:space-between; margin-bottom:10px; color:#e9eff8; font-size:12px; font-weight:750; }
    .layers-head small { color:#778699; font-size:9px; font-weight:500; }
    .layers-close { border:0; background:transparent; color:#9aa8b8; cursor:pointer; font-size:18px; line-height:1; }
    .layers-grid { display:grid; gap:8px; }
    .layer-row { display:grid; grid-template-columns:72px minmax(0,1fr); align-items:center; gap:8px; color:#93a1b2; font-size:10px; }
    .layer-row select { min-width:0; padding:7px 8px; border:1px solid #354252; border-radius:7px; background:#11161d; color:#dce7f5; font-size:10px; }
    .layer-row select:disabled { color:#8794a4; opacity:.8; }
    .layers-apply { width:100%; margin-top:11px; padding:8px 10px; border:1px solid #527eae; border-radius:7px; background:#253d58; color:#eaf4ff; cursor:pointer; font-size:10px; }
    .layers-apply:hover { background:#2f5277; }
    .layers-note { margin-top:8px; color:#758396; font-size:9px; line-height:1.4; }
    .layers-status { min-height:14px; margin-top:7px; color:#8fb5dd; font-size:9px; }
    .layer-setup-overlay { position:fixed; z-index:40; inset:0; display:grid; place-items:center; padding:18px; background:rgba(4,7,11,.78); backdrop-filter:blur(5px); }
    .layer-setup-overlay[hidden] { display:none; }
    .layer-setup-dialog { width:min(430px,94vw); padding:16px; border:1px solid #42536b; border-radius:13px; background:#171c24; box-shadow:0 25px 90px rgba(0,0,0,.6); }
    .layer-setup-head { display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:12px; }
    .layer-setup-head h2 { margin:0; color:#edf3fb; font-size:14px; } .layer-setup-head span { color:#8796aa; font-size:9px; }
    .layer-setup-close { border:0; background:transparent; color:#aab8c8; cursor:pointer; font-size:20px; }
    .layer-setup-form { display:grid; gap:9px; } .layer-setup-form label { display:grid; gap:4px; color:#9aa8b8; font-size:10px; }
    .layer-setup-form input { padding:8px 9px; border:1px solid #354252; border-radius:7px; outline:0; background:#10141a; color:#e5edf8; font-size:11px; }
    .layer-setup-form input:focus { border-color:#7bb8ff; } .layer-setup-security { color:#8292a6; font-size:9px; line-height:1.4; }
    .layer-setup-actions { display:flex; justify-content:flex-end; gap:7px; margin-top:4px; } .layer-setup-actions button { padding:7px 11px; border:1px solid #3b4d63; border-radius:7px; background:#202a37; color:#dce7f5; cursor:pointer; font-size:10px; }
    .layer-setup-actions .primary { background:#294b70; border-color:#5f91c5; } .layer-setup-actions button:disabled { opacity:.5; cursor:wait; }
    .model-dot { width:6px; height:6px; border-radius:50%; background:var(--blue); box-shadow:0 0 8px rgba(123,184,255,.8); }
    .stage-main { display:flex; flex:1; min-height:0; flex-direction:column; align-items:center; justify-content:center; padding:30px; }
    .voice-stage { position:relative; width:min(54vw,590px); height:min(54vw,590px); min-width:280px; min-height:280px; max-height:590px; border:1px solid #303c50; border-radius:18px; background:linear-gradient(145deg,rgba(20,28,42,.88),rgba(14,17,22,.76)); box-shadow:0 20px 70px rgba(0,0,0,.27), inset 0 0 50px rgba(95,139,209,.04); }
    .voice-stage::before, .voice-stage::after { position:absolute; width:35px; height:35px; border-color:#5b7699; border-style:solid; content:""; opacity:.78; }
    .voice-stage::before { top:16px; left:16px; border-width:1px 0 0 1px; } .voice-stage::after { right:16px; bottom:16px; border-width:0 1px 1px 0; }
    #hud-canvas { display:block; width:100%; height:100%; }
    .mic-icon { display:block; width:18px; height:18px; }
    .hud-topline { position:absolute; top:25px; left:0; width:100%; color:#8291a8; font-size:10px; font-weight:800; letter-spacing:3px; text-align:center; }
    .hud-metrics { position:absolute; top:43px; left:0; width:100%; color:#718198; font:9px ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.08em; text-align:center; }
    .hud-hint { position:absolute; bottom:40px; left:0; width:100%; color:#738196; font-size:10px; text-align:center; }
    .hud-hint strong { color:#dbe5f5; font-weight:700; }
    .hud-state { position:absolute; bottom:17px; left:0; width:100%; color:#8fa6c4; font-size:11px; font-weight:800; letter-spacing:4px; text-align:center; }
    .stage-caption { width:min(54vw,590px); margin-top:20px; color:#8793a2; font-size:11px; text-align:center; }
    .stage-caption strong { color:#d7dee8; font-weight:650; }
    .right-column { display:flex; min-width:0; min-height:0; flex-direction:column; background:#15171a; }
    .chat-panel { display:flex; min-height:0; flex:0 0 52%; flex-direction:column; border-bottom:1px solid var(--line); overflow:hidden; }
    .panel-heading { display:flex; align-items:center; justify-content:space-between; min-height:47px; padding:0 15px; border-bottom:1px solid var(--line); color:#e8ebef; font-size:12px; font-weight:750; letter-spacing:.03em; }
    .panel-heading small { color:#778292; font-size:9px; font-weight:650; letter-spacing:.1em; text-transform:uppercase; }
    #conversation { flex:1; min-height:0; overflow-y:auto; padding:15px 14px 8px; }
    .welcome { margin:12px 4px 0; padding:17px; border:1px solid #2b3440; border-radius:12px; background:linear-gradient(140deg,#1b2028,#181a1f); }
    .welcome-mark { display:grid; place-items:center; width:35px; height:35px; margin-bottom:12px; border-radius:11px; background:linear-gradient(135deg,#9ed5ff,#526dff); color:#081321; font-weight:900; }
    .welcome h1 { margin:0; font-size:17px; letter-spacing:-.03em; } .welcome p { margin:8px 0 14px; color:#8d98a7; font-size:11px; line-height:1.5; }
    .prompt-grid { display:grid; gap:6px; } .prompt-card { padding:8px 9px; border:1px solid #35404f; border-radius:8px; background:#20252d; cursor:pointer; text-align:left; }
    .prompt-card:hover { border-color:#5b7ea8; background:#27313d; } .prompt-card strong { display:block; color:#dce4ef; font-size:10px; } .prompt-card span { display:block; margin-top:3px; color:#8290a2; font-size:9px; }
    .message-row { display:flex; gap:9px; margin:0 0 15px; line-height:1.5; } .message-row.user { justify-content:flex-end; } .avatar { display:grid; place-items:center; flex:0 0 24px; width:24px; height:24px; margin-top:2px; border-radius:8px; color:#101318; font-size:9px; font-weight:850; }
    .avatar.user { background:#d9e0ea; } .avatar.assistant { background:linear-gradient(135deg,#a9dcff,#5875ff); } .message-body { min-width:0; max-width:84%; white-space:normal; overflow-wrap:anywhere; font-size:11px; } .message-row.user .message-body { white-space:pre-wrap; } .message-content p { margin:0 0 8px; } .message-content p:last-child { margin-bottom:0; } .message-content h1,.message-content h2,.message-content h3,.message-content h4,.message-content h5,.message-content h6 { margin:0 0 8px; color:#f3f6fb; font-size:14px; line-height:1.3; } .message-content ul,.message-content ol { margin:5px 0 8px; padding-left:19px; } .message-content li { margin:3px 0; } .message-content blockquote { margin:7px 0; padding:5px 9px; border-left:2px solid #6d83a7; color:#b4c0d0; background:rgba(93,116,153,.08); } .message-content code { padding:1px 4px; border:1px solid #303947; border-radius:4px; background:#14171c; color:#d7e4fa; font:10px ui-monospace,SFMono-Regular,Consolas,monospace; } .message-content pre { margin:8px 0; padding:9px; overflow:auto; border:1px solid #303947; border-radius:7px; background:#111419; color:#d7e4fa; font:10px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace; white-space:pre; } .message-content pre code { padding:0; border:0; background:transparent; } .message-content a { color:#9bbcf0; text-decoration:underline; text-underline-offset:2px; }
    .message-row.user .message-body { padding:8px 10px; border-radius:11px; background:#2c333d; color:#edf2f8; } .message-meta { margin-bottom:3px; color:#7e8b9c; font-size:9px; font-weight:700; letter-spacing:.05em; text-transform:uppercase; } .message-error { color:#ff9da5; }
    .composer-area { padding:8px 13px 13px; } .composer { display:flex; align-items:flex-end; gap:6px; padding:7px; border:1px solid #414b59; border-radius:12px; background:#20242a; }
    textarea { min-height:23px; max-height:115px; flex:1; resize:none; border:0; outline:0; background:transparent; color:var(--text); padding:6px 5px; font-size:11px; line-height:1.4; } textarea::placeholder { color:#6e7886; }
    .icon-button, .send-button { display:grid; place-items:center; width:31px; height:31px; padding:0; border:0; border-radius:8px; cursor:pointer; } .icon-button { background:transparent; color:#a5b0be; } .icon-button:hover { background:#303741; color:#fff; }
    .send-button { background:#e9eef5; color:#12151b; font-weight:850; } .send-button:hover { background:#fff; } .send-button:disabled, .icon-button:disabled { opacity:.45; cursor:wait; } .recording { background:#e96d77 !important; color:#25080c !important; }
    .audio-controls { display:flex; gap:7px; margin:6px 3px 0; } .audio-controls label { display:flex; min-width:0; align-items:center; gap:5px; color:#7d8998; font-size:9px; } .audio-controls select { min-width:0; max-width:150px; padding:3px 5px; border:1px solid #343d49; border-radius:6px; background:#171b21; color:#bfc9d7; font-size:9px; } .audio-route-actions { display:flex; align-items:center; gap:7px; margin:5px 3px 0; } .audio-route-button { padding:4px 7px; border:1px solid #527eae; border-radius:6px; background:#253d58; color:#eaf4ff; cursor:pointer; font-size:9px; } .audio-route-button:hover { background:#2f5277; } .audio-route-button:disabled { opacity:.55; cursor:wait; } .audio-route-status { min-width:0; overflow:hidden; color:#7f91a7; font-size:9px; text-overflow:ellipsis; white-space:nowrap; } .composer-footer { display:flex; align-items:center; justify-content:space-between; gap:8px; min-height:23px; margin:5px 3px 0; color:#707b89; font-size:9px; } .status-text { min-width:0; flex:1 1 auto; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .audio-signal { display:inline-flex; min-width:0; flex:0 1 auto; align-items:center; gap:5px; color:#7f91a7; font:9px ui-monospace,SFMono-Regular,Consolas,monospace; white-space:nowrap; } .audio-signal-dot { width:6px; height:6px; flex:0 0 auto; border-radius:50%; background:#657386; box-shadow:0 0 0 2px rgba(101,115,134,.12); } .audio-signal.captured .audio-signal-dot { background:#55d8a0; box-shadow:0 0 8px rgba(85,216,160,.8); } .audio-signal.waiting .audio-signal-dot { background:#e6b85c; box-shadow:0 0 6px rgba(230,184,92,.5); } .audio-signal.muted .audio-signal-dot { background:#657386; box-shadow:none; } .live-transcript { margin:4px 3px 0; padding:5px 7px; border-left:2px solid #7bb8ff; border-radius:4px; background:rgba(123,184,255,.07); color:#b9cbe3; font-size:9px; line-height:1.35; overflow-wrap:anywhere; } .vad-control-row { display:flex; align-items:center; gap:6px; min-height:20px; margin:2px 3px 0; color:#7f91a7; font-size:9px; } .vad-control-row label { flex:0 0 auto; color:#7f91a7; } .vad-control-row input[type=range] { width:96px; height:3px; accent-color:#7bb8ff; cursor:pointer; } .vad-control-row output { min-width:29px; color:#b5c9e2; font:9px ui-monospace,SFMono-Regular,Consolas,monospace; text-align:right; } .composer-hint { flex:0 0 auto; white-space:nowrap; }
    .panel-resizer { display:flex; flex:0 0 9px; align-items:center; justify-content:center; border-top:1px solid #2a3039; border-bottom:1px solid #252a31; background:#17191d; cursor:row-resize; touch-action:none; } .panel-resizer::after { width:42px; height:2px; border-radius:2px; background:#596679; content:""; } .panel-resizer:hover::after, .panel-resizer:focus-visible::after { background:#9bbcf0; } body.resizing { user-select:none; cursor:row-resize; }
    .activity-panel { display:flex; min-height:180px; flex:1 1 auto; flex-direction:column; overflow:hidden; } #activity { min-height:0; flex:1; overflow-y:auto; padding:10px 12px 15px; }
    .activity-card { margin:0 0 7px; padding:9px 10px; border:1px solid #2c333d; border-left:3px solid #667488; border-radius:8px; background:#1b1e23; } .activity-card.running { border-left-color:var(--violet); } .activity-card.queued { border-left-color:#667488; } .activity-card.completed { border-left-color:var(--green); opacity:.88; } .activity-card.failed { border-left-color:var(--red); }
    .activity-head { display:flex; align-items:center; gap:7px; min-width:0; } .activity-dot { width:6px; height:6px; flex:0 0 auto; border-radius:50%; background:#77879b; } .running .activity-dot { background:var(--violet); box-shadow:0 0 8px var(--violet); animation:pulse 1.1s ease-in-out infinite; } .completed .activity-dot { background:var(--green); } .failed .activity-dot { background:var(--red); }
    .activity-title { overflow:hidden; color:#dfe5ee; font-size:9px; font-weight:850; letter-spacing:1px; text-overflow:ellipsis; white-space:nowrap; } .activity-badge { margin-left:auto; color:#7c8796; font-size:8px; font-weight:800; letter-spacing:.08em; } .activity-detail { margin:5px 0 0 13px; overflow:hidden; color:#8994a3; font-size:10px; line-height:1.35; text-overflow:ellipsis; white-space:nowrap; }
    .activity-prompt { margin:6px 0 0 13px; overflow:hidden; color:#646f7d; font-size:9px; text-overflow:ellipsis; white-space:nowrap; } .activity-timing { margin:5px 0 0 13px; color:#738092; font-size:9px; } .activity-log { margin:7px 0 0 13px; border-top:1px solid #2a313b; color:#93a2b5; font-size:9px; } .activity-log summary { padding:6px 0 2px; color:#9eb2cb; cursor:pointer; list-style-position:inside; } .activity-log summary:hover { color:#dce8f7; } .activity-events { display:grid; gap:6px; max-height:180px; overflow:auto; padding:3px 0 2px; } .activity-event { padding:5px 7px; border-left:2px solid #39465a; border-radius:4px; background:#15191f; } .activity-event-head { color:#b8c9df; font:8px ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.04em; } .activity-event-function { margin-top:2px; color:#79a8db; font-size:8px; } .activity-event-detail { margin-top:3px; color:#8491a2; line-height:1.35; overflow-wrap:anywhere; } @keyframes pulse { 0%,100% { opacity:.45; transform:scale(.85); } 50% { opacity:1; transform:scale(1.15); } }
    .workspace-overlay { position:fixed; z-index:30; inset:0; display:grid; place-items:center; padding:22px; background:rgba(4,7,11,.76); backdrop-filter:blur(5px); }
    .workspace-overlay[hidden] { display:none; }
    .workspace-dialog { display:flex; width:min(900px,96vw); max-height:min(720px,90vh); flex-direction:column; overflow:hidden; border:1px solid #3d4b60; border-radius:14px; background:#171b22; box-shadow:0 25px 90px rgba(0,0,0,.55); }
    .workspace-dialog header { display:flex; align-items:center; justify-content:space-between; padding:15px 17px; border-bottom:1px solid #303947; }
    .workspace-dialog h2 { margin:0; font-size:14px; } .workspace-dialog header span { color:#8290a2; font-size:10px; }
    .workspace-close { border:0; background:transparent; color:#aab5c4; cursor:pointer; font-size:20px; line-height:1; }
    .workspace-toolbar { display:flex; gap:7px; padding:11px 14px; border-bottom:1px solid #2c3441; }
    .workspace-toolbar input { min-width:0; flex:1; padding:8px 9px; border:1px solid #3b4655; border-radius:7px; outline:0; background:#10141a; color:#e7edf6; font:11px ui-monospace,SFMono-Regular,Consolas,monospace; }
    .workspace-toolbar input:focus { border-color:#7bb8ff; } .workspace-action { padding:7px 10px; border:1px solid #3b4655; border-radius:7px; background:#222a35; color:#dce7f5; cursor:pointer; font-size:10px; } .workspace-action:hover { background:#2d3a4b; }
    .workspace-summary { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:9px 14px; color:#8998aa; font-size:10px; }
    .workspace-summary strong { color:#dce6f3; font-weight:700; } .workspace-status { min-height:16px; padding:0 14px 8px; color:#7e8d9f; font-size:10px; }
    .workspace-content { display:grid; min-height:260px; grid-template-columns:minmax(220px,.8fr) minmax(300px,1.2fr); gap:10px; padding:0 14px 14px; }
    .workspace-entries, .workspace-preview { min-height:0; overflow:auto; border:1px solid #2d3745; border-radius:8px; background:#10141a; }
    .workspace-entry { display:flex; align-items:center; gap:7px; width:100%; padding:8px 9px; border:0; border-bottom:1px solid #202832; background:transparent; color:#b9c7d8; cursor:pointer; text-align:left; font:10px ui-monospace,SFMono-Regular,Consolas,monospace; }
    .workspace-entry:hover { background:#202a36; color:#fff; } .workspace-entry.directory { color:#9fc5ff; } .workspace-entry.file { color:#b8c4d2; }
    .workspace-preview { margin:0; padding:10px; color:#c6d4e5; font:10px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; white-space:pre-wrap; }
    @media (max-width:1050px) { .app { grid-template-columns:190px minmax(300px,1fr) minmax(315px,390px); } .voice-stage { width:min(48vw,460px); height:min(48vw,460px); } .stage-caption { width:min(48vw,460px); } }
    @media (max-width:780px) { body { overflow:auto; } .app { display:flex; min-height:100vh; height:auto; flex-direction:column; } .sidebar { flex:0 0 auto; min-height:auto; border-right:0; border-bottom:1px solid var(--line); } .sidebar .project-card { display:none; } .stage { min-height:500px; border-right:0; border-bottom:1px solid var(--line); } .voice-stage { width:min(88vw,470px); height:min(88vw,470px); } .stage-caption { width:88vw; } .right-column { min-height:650px; } }
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="brand-row"><div class="brand-mark">✦</div><div><div class="brand">DU-ME 4</div><div class="subbrand">VOICE WORKSPACE</div></div></div>
      <button class="new-chat" id="new-chat"><span class="plus">＋</span><span>New conversation</span></button>
      <button class="service-restart" id="restart-service" type="button">↻ Restart DU-ME 4 service</button>
      <div><div class="section-label">Workspace</div><div class="nav"><button class="nav-item active" id="conversation-nav" type="button"><span class="nav-icon">⌘</span><span>Conversation</span></button><button class="nav-item" id="files-tools-nav" type="button"><span class="nav-icon">▱</span><span>Files & tools</span></button><button class="nav-item" id="background-nav" type="button"><span class="nav-icon">◷</span><span>Background work</span></button></div></div>
      <div class="project-card"><div class="project-title">DU-ME 4 · Voice agent</div><div class="project-path">du-me-4-voice</div><div class="runtime"><span class="dot" id="runtime-dot"></span><span id="runtime-label">DU-ME 4 runtime checking</span></div></div>
    </aside>
    <main class="stage">
      <header class="topbar"><div class="breadcrumbs"><span>DU-ME 4</span><span>/</span><strong>Voice workspace</strong></div><div class="topbar-actions"><label class="permission-control">Permissions<select id="permission-select" aria-label="Permission level"></select></label><button class="layers-toggle" id="layers-toggle" type="button">Layers</button><div class="model-pill"><span class="model-dot"></span><span id="model-label">DU-ME 4 runtime</span><span id="health">checking</span></div></div></header>
      <aside class="layers-panel" id="layers-panel" hidden><div class="layers-head"><span>Model layers</span><span><small>live runtime</small> <button class="layers-close" id="layers-close" type="button" aria-label="Close model layers">×</button></span></div><div class="layers-grid"><label class="layer-row"><span>Model</span><select id="layer-model"></select></label><label class="layer-row"><span>ASR</span><select id="layer-asr"></select></label><label class="layer-row"><span>VAD</span><select id="layer-vad"></select></label><label class="layer-row"><span>TTS</span><select id="layer-tts"></select></label></div><button class="layers-apply" id="layers-apply" type="button">Apply layer settings</button><div class="layers-note">Each layer can use a built-in choice or Add model… to open the layer-specific API-key setup. ASR choices are independent: only the selected provider runs, with no automatic Qwen→Whisper fallback. Available local choices include Faster-Whisper tiny/base and Moonshine. Keys stay in the private runtime credential store and are never returned.</div><div class="layers-status" id="layers-status"></div></aside>
      <section class="stage-main"><div class="voice-stage" aria-label="Dynamic DU-ME 4 voice interface"><canvas id="hud-canvas"></canvas><div class="hud-topline">DYNAMIC VOICE INTERFACE</div><div class="hud-metrics" id="hud-metrics">MIC LEVEL 0% · RMS 0%</div><div class="hud-hint"><strong>MIC</strong> drives the live ring · <strong>DU-ME 4</strong> drives the activity</div><div class="hud-state" id="hud-state">IDLE</div></div><div class="stage-caption"><strong>Text and voice share the DU-ME 4 conversation.</strong><br>Long retrieval work can continue in the background while a new prompt finishes here.</div></section>
    </main>
    <section class="right-column">
      <section class="chat-panel"><div class="panel-heading"><span>Chat conversation</span><small>DU-ME 4</small></div><div id="conversation" aria-live="polite"><div class="welcome" id="welcome"><div class="welcome-mark">✦</div><h1>What are we building?</h1><p>Ask DU-ME 4 to inspect the repository, plan a change, or research the available evidence. Background work stays visible below.</p><div class="prompt-grid"><button class="prompt-card" data-prompt="Inspect this DU-ME 4 workspace and summarize its current architecture."><strong>Inspect the workspace</strong><span>Retrieve evidence from the workspace.</span></button><button class="prompt-card" data-prompt="Run a retrieval-oriented benchmark review of the repository docs and cite the relevant paths."><strong>Research with DU-ME 4</strong><span>Read-only retrieval and cited synthesis.</span></button><button class="prompt-card" data-prompt="Give me a one-sentence health check."><strong>Quick check</strong><span>Should finish without waiting for a long task.</span></button></div></div></div><div class="composer-area"><form id="chat-form" class="composer"><button type="button" class="icon-button" id="record" aria-label="Mute microphone" title="Mute microphone"><svg class="mic-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"></rect><path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"></path></svg></button><textarea id="prompt" rows="1" autocomplete="off" placeholder="Message DU-ME 4…"></textarea><button type="submit" class="send-button" id="send" aria-label="Send message">↑</button></form><div class="audio-controls"><label>Microphone<select id="mic-select" aria-label="Microphone selection"><option value="browser">Laptop microphone (browser)</option><option value="pi:default">Pi microphone (Pi default)</option></select></label><label>Speaker<select id="speaker-select" aria-label="Speaker selection"><option value="">Default speaker</option></select></label></div><div class="audio-route-actions"><button type="button" class="audio-route-button" id="connect-pi-audio">Connect Pi audio</button><span class="audio-route-status" id="audio-route-status">Select a Pi microphone and speaker, or connect both here.</span></div><div class="composer-footer"><span class="status-text" id="status"></span><span class="audio-signal muted" id="audio-signal" aria-live="polite" title="Microphone signal status"><span class="audio-signal-dot" aria-hidden="true"></span><span id="audio-signal-text">MIC MUTED · no capture</span></span><span class="composer-hint">Live web lookup · Enter ↵</span></div><div class="live-transcript" id="live-transcript" aria-live="polite" hidden></div><div class="vad-control-row" title="Higher values accept quieter speech"><label for="vad-sensitivity">VAD filter</label><input id="vad-sensitivity" type="range" min="0" max="100" step="1" value="50" aria-label="VAD filter sensitivity"><output id="vad-sensitivity-value" for="vad-sensitivity">50%</output></div></div></section>
      <div class="panel-resizer" id="panel-resizer" role="separator" aria-label="Resize chat and background activity panels" aria-orientation="horizontal" tabindex="0"></div><section class="activity-panel"><div class="panel-heading"><span>Background activity</span><small>DU-ME 4 STAGE EVENTS</small></div><div id="activity"><div id="activity-empty" style="padding:18px 5px;color:#687484;font-size:10px;line-height:1.5;">No active work. Prompt progress, retrieval context, tool use, approvals, and completion appear here.</div></div></section>
    </section>
  </div>
  <div class="workspace-overlay" id="workspace-overlay" hidden>
    <section class="workspace-dialog" role="dialog" aria-modal="true" aria-labelledby="workspace-title">
      <header><div><h2 id="workspace-title">Files &amp; tools</h2><span>All agent file access stays inside this project folder.</span></div><button class="workspace-close" id="workspace-close" type="button" aria-label="Close Files and tools">×</button></header>
      <div class="workspace-toolbar"><input id="workspace-path" value="." aria-label="Working directory relative to project root"><button class="workspace-action" id="workspace-set" type="button">Use folder</button><button class="workspace-action" id="workspace-refresh" type="button">Refresh</button></div>
      <div class="workspace-summary"><span id="workspace-root">Project folder: loading…</span><span id="workspace-browse"></span></div>
      <div class="workspace-content"><div class="workspace-entries" id="workspace-entries"><div style="padding:12px;color:#7e8d9f;font-size:10px;">Open Files &amp; tools to load the project.</div></div><pre class="workspace-preview" id="workspace-preview">Select a text file to preview it here.</pre></div>
      <div class="workspace-status" id="workspace-status"></div>
    </section>
  </div>
  <div class="layer-setup-overlay" id="layer-setup-overlay" hidden>
    <section class="layer-setup-dialog" role="dialog" aria-modal="true" aria-labelledby="layer-setup-title">
      <div class="layer-setup-head"><div><h2 id="layer-setup-title">Add model</h2><span id="layer-setup-layer">Model layer</span></div><button class="layer-setup-close" id="layer-setup-close" type="button" aria-label="Close model setup">×</button></div>
      <form class="layer-setup-form" id="layer-setup-form">
        <label>Model ID<input id="layer-setup-model" name="model" required autocomplete="off" placeholder="provider/model-name"></label>
        <label>OpenAI-compatible base URL<input id="layer-setup-base-url" name="base_url" type="url" autocomplete="url" placeholder="https://provider.example/v1"></label>
        <label id="layer-setup-voice-wrap" hidden>Voice (TTS only)<input id="layer-setup-voice" name="voice" autocomplete="off" placeholder="aiden"></label>
        <label>API key<input id="layer-setup-api-key" name="api_key" type="password" autocomplete="new-password" placeholder="Leave blank for a keyless/local endpoint"></label>
        <div class="layer-setup-security">The key is sent only to this DU‑ME 4 service, stored in its private runtime credential file, and never shown again or included in API responses.</div>
        <div class="layer-setup-actions"><button type="button" id="layer-setup-cancel">Cancel</button><button type="submit" class="primary" id="layer-setup-save">Save model</button></div>
      </form>
      <div class="layers-status" id="layer-setup-status"></div>
    </section>
  </div>
  <script>
    const conversation = document.getElementById('conversation');
    const welcome = document.getElementById('welcome');
    const form = document.getElementById('chat-form');
    const prompt = document.getElementById('prompt');
    const send = document.getElementById('send');
    const record = document.getElementById('record');
    const status = document.getElementById('status');
    const activity = document.getElementById('activity');
    const health = document.getElementById('health');
    const modelLabel = document.getElementById('model-label');
    const runtimeLabel = document.getElementById('runtime-label');
    const canvas = document.getElementById('hud-canvas');
    const ctx = canvas.getContext('2d');
    const micSelect = document.getElementById('mic-select');
    const speakerSelect = document.getElementById('speaker-select');
    const connectPiAudioButton = document.getElementById('connect-pi-audio');
    const audioRouteStatus = document.getElementById('audio-route-status');
    const permissionSelect = document.getElementById('permission-select');
    const layersToggle = document.getElementById('layers-toggle');
    const layersPanel = document.getElementById('layers-panel');
    const layersClose = document.getElementById('layers-close');
    const layerModel = document.getElementById('layer-model');
    const layerAsr = document.getElementById('layer-asr');
    const layerVad = document.getElementById('layer-vad');
    const layerTts = document.getElementById('layer-tts');
    const layersApply = document.getElementById('layers-apply');
    const layersStatus = document.getElementById('layers-status');
    const layerSetupOverlay = document.getElementById('layer-setup-overlay');
    const layerSetupForm = document.getElementById('layer-setup-form');
    const layerSetupTitle = document.getElementById('layer-setup-title');
    const layerSetupLayer = document.getElementById('layer-setup-layer');
    const layerSetupModel = document.getElementById('layer-setup-model');
    const layerSetupBaseUrl = document.getElementById('layer-setup-base-url');
    const layerSetupVoiceWrap = document.getElementById('layer-setup-voice-wrap');
    const layerSetupVoice = document.getElementById('layer-setup-voice');
    const layerSetupApiKey = document.getElementById('layer-setup-api-key');
    const layerSetupStatus = document.getElementById('layer-setup-status');
    const addModelChoice = '__add_model__';
    let layerSetupKey = '';
    const hudState = document.getElementById('hud-state');
    const tasks = new Map();
    const renderedResponses = new Set();
    const workspaceOverlay = document.getElementById('workspace-overlay');
    const workspacePath = document.getElementById('workspace-path');
    const workspaceEntries = document.getElementById('workspace-entries');
    const workspacePreview = document.getElementById('workspace-preview');
    const workspaceRoot = document.getElementById('workspace-root');
    const workspaceBrowse = document.getElementById('workspace-browse');
    const workspaceStatus = document.getElementById('workspace-status');
    const hudMetrics = document.getElementById('hud-metrics');
    const audioSignal = document.getElementById('audio-signal');
    const audioSignalText = document.getElementById('audio-signal-text');
    const liveTranscript = document.getElementById('live-transcript');
    const vadSlider = document.getElementById('vad-sensitivity');
    const vadSensitivityValue = document.getElementById('vad-sensitivity-value');
    let vadSensitivity = 0.5; let vadSyncTimer = null;
    let hudMode = 'IDLE'; let inputLevel = 0; let inputRms = 0; let orbHue = 220; let orbPhase = 0; let orbRms = 0; let orbFlashUntil = 0; let orbLastTime = 0; let microphoneMuted = false;
    let recording = false; let audioContext = null; let source = null; let processor = null; let stream = null; let audioChunks = []; let currentAudio = null; let audioSourceInitialized = false;
    const panelResizer = document.getElementById('panel-resizer');
    const chatPanel = document.querySelector('.chat-panel');
    const rightColumn = document.querySelector('.right-column');
    let resizePointer = null;

    function setChatHeight(percent) { const value = Math.max(30, Math.min(70, Number(percent) || 52)); chatPanel.style.flexBasis = `${value}%`; panelResizer.dataset.chatHeight = String(value); }
    function resizePanelsFromY(clientY) { const bounds = rightColumn.getBoundingClientRect(); if (bounds.height > 0) setChatHeight(((clientY - bounds.top) / bounds.height) * 100); }
    panelResizer.addEventListener('pointerdown', event => { resizePointer = event.pointerId; panelResizer.setPointerCapture(event.pointerId); document.body.classList.add('resizing'); });
    panelResizer.addEventListener('pointermove', event => { if (resizePointer !== null) resizePanelsFromY(event.clientY); });
    function endResize(event) { if (resizePointer === event.pointerId) { resizePointer = null; document.body.classList.remove('resizing'); } }
    panelResizer.addEventListener('pointerup', endResize); panelResizer.addEventListener('pointercancel', endResize);
    panelResizer.addEventListener('keydown', event => { if (event.key === 'ArrowUp' || event.key === 'ArrowDown') { event.preventDefault(); const current = Number(panelResizer.dataset.chatHeight || 52); setChatHeight(current + (event.key === 'ArrowUp' ? -3 : 3)); } });

    function esc(value) { const el = document.createElement('div'); el.textContent = String(value ?? ''); return el.innerHTML; }
    function formatClock(value) { const date = value ? new Date(value) : new Date(); if (Number.isNaN(date.getTime())) return ''; return date.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'}); }
    function formatElapsed(ms) { const seconds = Math.max(0, Number(ms || 0)) / 1000; if (seconds < 1) return Math.round(seconds * 1000) + ' ms'; if (seconds < 60) return seconds.toFixed(1) + ' s'; const minutes = Math.floor(seconds / 60); return minutes + 'm ' + Math.round(seconds % 60) + 's'; }
    function taskElapsed(task) { if (task.elapsed_ms != null) return Number(task.elapsed_ms); const start = Date.parse(task.started_at || task.created_at || ''); return Number.isFinite(start) ? Math.max(0, Date.now() - start) : 0; }
    function activityFunction(task) { const latest = (task.events || []).slice(-1)[0] || {}; const descriptor = `${String(latest.title || task.stage || '')} ${String(latest.detail || '')}`.toUpperCase(); if (descriptor.includes('WEB SEARCH')) return 'web_search'; if (descriptor.includes('BASH') || descriptor.includes('SHELL')) return 'bash'; if (descriptor.includes('GREP')) return 'grep'; if (descriptor.includes('COMMAND')) return 'commands'; if (descriptor.includes('TOOL CALL') || descriptor.includes('TOOL USE')) return 'tool call'; if (descriptor.includes('RETRIEVAL') || descriptor.includes('SYNTHESIS')) return 'tool call · workspace search'; if (descriptor.includes('MARKET')) return 'tool call · market lookup'; if (descriptor.includes('GITHUB')) return 'tool call · github_pages'; if (descriptor.includes('SPECIALIST') || descriptor.includes('TEAM')) return 'multi-agent'; if (descriptor.includes('CONCURRENT')) return 'isolated session'; if (descriptor.includes('SELF-CHECK')) return 'self-check'; if (descriptor.includes('PROMPT') || descriptor.includes('WORK')) return 'model call'; return 'task setup'; }
    function timingText(task) { const when = formatClock(task.created_at); const action = activityFunction(task); const suffix = action ? ' · function: ' + action : ''; if (task.status === 'running' || task.status === 'queued') return when + ' · running for ' + formatElapsed(taskElapsed(task)) + suffix; return when + ' · elapsed ' + formatElapsed(task.elapsed_ms) + suffix; }
    function addMessage(kind, text, taskId, sourceUrl, timestamp, elapsedMs) { if (welcome) welcome.style.display = 'none'; const row = document.createElement('div'); row.className = 'message-row ' + kind; if (taskId) row.dataset.taskId = taskId; const avatar = document.createElement('div'); avatar.className = 'avatar ' + kind; avatar.textContent = kind === 'user' ? 'You' : '✦'; const body = document.createElement('div'); body.className = 'message-body'; const meta = document.createElement('div'); meta.className = 'message-meta'; const label = kind === 'user' ? 'You' : 'DU-ME 4'; meta.textContent = label + ' · ' + formatClock(timestamp) + (elapsedMs != null ? ' · elapsed ' + formatElapsed(elapsedMs) : ''); body.append(meta); const content = document.createElement('div'); content.textContent = text; body.append(content); if (sourceUrl) { const source = document.createElement('a'); source.href = sourceUrl; source.target = '_blank'; source.rel = 'noopener noreferrer'; source.textContent = 'Open market source'; source.style.cssText = 'display:inline-block;margin-top:7px;color:#9bbcf0;font-size:10px;'; body.append(source); } if (kind === 'user') row.append(body, avatar); else row.append(avatar, body); conversation.append(row); row.scrollIntoView({behavior:'smooth', block:'end'}); return row; }
    function addError(text) {
      const message = String(text || 'Voice request failed');
      const now = Date.now();
      // A muted/invalid capture can finish several queued requests with the
      // same provider error. Keep the conversation readable while retaining
      // the first diagnostic for the user.
      if (message === lastVoiceError && now - lastVoiceErrorAt < 5000) return;
      lastVoiceError = message; lastVoiceErrorAt = now;
      if (welcome) welcome.style.display = 'none'; const row = document.createElement('div'); row.className = 'message-row assistant'; const avatar = document.createElement('div'); avatar.className = 'avatar assistant'; avatar.textContent = '!'; const body = document.createElement('div'); body.className = 'message-body message-error'; body.textContent = message; row.append(avatar, body); conversation.append(row); row.scrollIntoView({behavior:'smooth', block:'end'});
    }
    function setHud(next) { hudMode = String(next || 'IDLE').toUpperCase(); hudState.textContent = hudMode; hudState.style.color = {IDLE:'#8fa6c4',LISTENING:'#55d8a0',THINKING:'#b39aff',PROCESSING:'#7bb8ff',SPEAKING:'#ffca69',OFFLINE:'#f57882'}[hudMode] || '#8fa6c4'; }
    function updateAudioSignal() { if (!audioSignal || !audioSignalText) return; const level = Math.round(inputLevel * 100); const rms = Math.round(Math.min(1, inputRms * 5) * 100); const muted = microphoneMuted || !recording; const captured = !muted && inputRms >= 0.008; audioSignal.classList.toggle('captured', captured); audioSignal.classList.toggle('waiting', !muted && !captured); audioSignal.classList.toggle('muted', muted); audioSignalText.textContent = microphoneMuted ? 'MIC MUTED · no capture' : !recording ? 'MIC OFF · no capture' : `MIC ${level}% · RMS ${rms}% · ${captured ? 'signal captured' : 'waiting'}`; }
    function updateInputLevel(value, rms) { inputLevel = Math.max(inputLevel, Math.max(0, Math.min(1, Number(value) || 0))); if (rms != null) inputRms = Math.max(inputRms, Math.max(0, Math.min(1, Number(rms) || 0))); }
    function setVadSensitivity(value, persist) { let normalized = Number(value); if (normalized > 1) normalized /= 100; vadSensitivity = Math.max(0, Math.min(1, Number.isFinite(normalized) ? normalized : 0.5)); if (vadSlider) vadSlider.value = String(Math.round(vadSensitivity * 100)); if (vadSensitivityValue) vadSensitivityValue.textContent = Math.round(vadSensitivity * 100) + '%'; if (persist) { try { localStorage.setItem('du-me-4-vad-sensitivity', String(vadSensitivity)); } catch (_) {} } }
    async function syncVadSensitivity() { try { const response = await fetch('/api/vad', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({sensitivity:vadSensitivity})}); const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'VAD setting unavailable'); } catch (error) { console.warn('VAD setting sync failed', error); } }
    async function loadVadSensitivity() { let saved = null; try { const value = localStorage.getItem('du-me-4-vad-sensitivity'); if (value !== null) saved = Number(value); } catch (_) {} if (saved === null || !Number.isFinite(saved)) { try { const response = await fetch('/api/vad', {cache:'no-store'}); const data = await response.json(); if (response.ok && data.ok) saved = Number(data.sensitivity); } catch (_) {} } setVadSensitivity(saved == null ? 0.5 : saved, false); syncVadSensitivity(); }
    function browserVadThresholds() { const startMultiplier = 5.5 - (3 * vadSensitivity); const endMultiplier = 3.2 - (1.6 * vadSensitivity); const startFloor = 0.016 - (0.008 * vadSensitivity); const endFloor = 0.009 - (0.006 * vadSensitivity); return {start: Math.max(0.025, browserNoiseFloor * startMultiplier + startFloor), end: Math.max(0.014, browserNoiseFloor * endMultiplier + endFloor)}; }
    vadSlider?.addEventListener('input', () => { setVadSensitivity(Number(vadSlider.value) / 100, true); clearTimeout(vadSyncTimer); vadSyncTimer = setTimeout(syncVadSensitivity, 180); });
    function resizeHud() { const box = canvas.getBoundingClientRect(); const dpr = Math.min(window.devicePixelRatio || 1, 2); canvas.width = Math.max(1, Math.round(box.width*dpr)); canvas.height = Math.max(1, Math.round(box.height*dpr)); ctx.setTransform(dpr,0,0,dpr,0,0); canvas._w = box.width; canvas._h = box.height; }
    function hudFrame(timestamp) {
      const dt = orbLastTime ? Math.min(.10, Math.max(0, timestamp - orbLastTime) / 1000) : .016;
      orbLastTime = timestamp;
      inputLevel *= .96; inputRms *= .96;
      const W = canvas._w || 0, H = canvas._h || 0;
      if (!W || !H) { requestAnimationFrame(hudFrame); return; }
      const hues = {IDLE:220, LISTENING:155, THINKING:264, PROCESSING:205, SPEAKING:42, OFFLINE:0};
      const targetHue = hues[hudMode] ?? hues.IDLE;
      orbHue += (targetHue - orbHue) * .08;
      const thinking = hudMode === 'THINKING' || hudMode === 'PROCESSING';
      const speaking = assistantSpeaking || hudMode === 'SPEAKING';
      const stateActivity = speaking
        ? .35 + .25 * Math.abs(Math.sin(timestamp / 220))
        : thinking ? .25 + .18 * Math.abs(Math.sin(timestamp / 160)) : .012;
      const micActivity = hudMode === 'LISTENING' ? inputLevel : 0;
      const targetLevel = Math.max(micActivity, stateActivity);
      orbRms += (targetLevel - orbRms) * (targetLevel > orbRms ? .48 : .18);
      const liveLevel = Math.max(inputLevel, orbRms);
      const live = speaking || (!microphoneMuted && liveLevel > .035);
      const rate = (microphoneMuted && !speaking) ? .12 : .30 + (thinking ? 1.55 : 0) + (speaking ? 1.10 : 0);
      orbPhase += dt * rate;
      if (hudMetrics) hudMetrics.textContent = `MIC LEVEL ${Math.round(inputLevel * 100)}% · RMS ${Math.round(orbRms * 100)}%`; updateAudioSignal();
      const size = Math.min(W, H), cx = W / 2, cy = H * .42;
      const radius = size * .29;
      const coreColor = speaking ? '#f2b84b' : (microphoneMuted ? '#7188a8' : (thinking ? '#b39aff' : (hudMode === 'LISTENING' ? '#68efbe' : '#7bb8ff')));
      const dimmed = microphoneMuted && !speaking;
      const cssColor = (alpha) => {
        const hex = coreColor.slice(1); const r = parseInt(hex.slice(0, 2), 16); const g = parseInt(hex.slice(2, 4), 16); const b = parseInt(hex.slice(4, 6), 16);
        return `rgba(${r},${g},${b},${Math.max(0, Math.min(1, alpha))})`;
      };
      ctx.clearRect(0, 0, W, H);
      const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, radius * 1.18);
      glow.addColorStop(0, cssColor(.18 + liveLevel * .20));
      glow.addColorStop(.42, cssColor(.08 + liveLevel * .10));
      glow.addColorStop(1, cssColor(0));
      ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(cx, cy, radius * 1.18, 0, Math.PI * 2); ctx.fill();
      for (const [rx, ry, tilt, speed, opacity, width] of [[.96,.39,16,1,.58,1.7],[.82,.56,-34,-.72,.38,1.2],[.68,.87,62,.55,.26,1]]) {
        ctx.save(); ctx.translate(cx, cy); ctx.rotate((tilt * Math.PI / 180) + orbPhase * speed); ctx.beginPath(); ctx.ellipse(0, 0, radius * rx, radius * ry, 0, 0, Math.PI * 2); ctx.strokeStyle = cssColor(opacity); ctx.lineWidth = width; ctx.stroke(); ctx.restore();
      }
      const count = 72, ring = radius * .73;
      for (let index = 0; index < count; index += 1) {
        const angle = orbPhase * .70 + index * (Math.PI * 2 / count);
        const wobble = .5 + .5 * Math.sin(orbPhase * 4.2 + index * .61);
        const idle = .012 + .008 * Math.sin(orbPhase * 1.3 + index * .43);
        const height = radius * (idle + (live ? liveLevel * (.07 + .10 * wobble) : 0));
        ctx.beginPath(); ctx.moveTo(cx + Math.cos(angle) * ring, cy + Math.sin(angle) * ring); ctx.lineTo(cx + Math.cos(angle) * (ring + height), cy + Math.sin(angle) * (ring + height)); ctx.strokeStyle = cssColor(.30 + liveLevel * .62); ctx.lineWidth = index % 3 ? 1.2 : 1.7; ctx.stroke();
      }
      const coreRadius = radius * (.285 + liveLevel * .055);
      const core = ctx.createRadialGradient(cx - radius * .08, cy - radius * .10, 0, cx, cy, coreRadius * 1.35);
      core.addColorStop(0, `rgba(255,255,255,${dimmed ? .42 : .90})`);
      core.addColorStop(.20, cssColor(dimmed ? .30 : .72));
      core.addColorStop(.72, cssColor(dimmed ? .08 : .16));
      core.addColorStop(1, cssColor(0));
      ctx.fillStyle = core; ctx.beginPath(); ctx.arc(cx, cy, coreRadius * 1.35, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(cx, cy, coreRadius, 0, Math.PI * 2); ctx.strokeStyle = cssColor(live ? .70 : .40); ctx.lineWidth = 1.4; ctx.stroke();
      const scanRadius = radius * .45; ctx.beginPath(); ctx.arc(cx, cy, scanRadius, (orbPhase * (thinking ? 18 : (live ? 12 : 6))) % (Math.PI * 2), (orbPhase * (thinking ? 18 : (live ? 12 : 6))) % (Math.PI * 2) + Math.PI * .43); ctx.strokeStyle = `rgba(255,255,255,${live ? .52 : .28})`; ctx.lineWidth = 1.2; ctx.stroke();
      const stateY = Math.min(H - 74, cy + size * .38), waveY = H - 70, bars = 48, span = Math.min(W * .60, 420), barWidth = span / bars, mid = (bars - 1) / 2;
      for (let i = 0; i < bars; i += 1) {
        const envelope = (1 - Math.abs(i - mid) / mid) ** .7; const shimmer = .55 + .45 * Math.sin(orbPhase * 1.8 + i * .7); const idleHeight = 2 + 1.5 * Math.sin(orbPhase * .6 + i * .6); const height = dimmed ? 1.5 : Math.max(1.5, Math.min(24, idleHeight + liveLevel * 22 * envelope * shimmer)); const x = cx - span / 2 + i * barWidth; ctx.fillStyle = cssColor(liveLevel > .05 ? .35 + .65 * envelope : .25 + .20 * envelope); ctx.fillRect(x, waveY - height, Math.max(1.5, barWidth - 2), height); ctx.fillStyle = cssColor(.10); ctx.fillRect(x, waveY + 1.5, Math.max(1.5, barWidth - 2), height * .45);
      }
      if (performance.now() < orbFlashUntil) { const remaining = (orbFlashUntil - performance.now()) / 600; ctx.beginPath(); ctx.arc(cx, cy, radius + 12, 0, Math.PI * 2); ctx.strokeStyle = `rgba(245,120,130,${Math.max(0, remaining) * .9})`; ctx.lineWidth = 5; ctx.stroke(); }
      requestAnimationFrame(hudFrame);
    }
    function updateHudFromTasks() { const active=[...tasks.values()].filter(t=>['queued','running'].includes(t.status)); if(assistantSpeaking){setHud('SPEAKING');return;} if(recording){setHud('LISTENING');return;} if(active.length){setHud(active.some(t=>t.rag)?'PROCESSING':'THINKING'); status.textContent=`${active.length} task${active.length===1?'':'s'} in progress`; return;} if(hudMode==='THINKING'||hudMode==='PROCESSING') setHud('IDLE'); if(!status.textContent.includes('failed')) status.textContent=''; }
    async function playAudio(data) { if(!data) return; if(currentAudio){currentAudio.pause();currentAudio.src='';} const audio = new Audio(data); currentAudio = audio; audio.preload = 'auto'; audio.addEventListener('ended',()=>{if(currentAudio===audio)currentAudio=null;assistantSpeaking=false;stopDuplexMonitor();if(![...tasks.values()].some(t=>['queued','running'].includes(t.status))&&!recording)setHud('IDLE');},{once:true}); try { assistantSpeaking=true; setHud('SPEAKING'); await audio.play(); } catch(error) { if(currentAudio===audio){audio.pause();audio.src='';currentAudio=null;} assistantSpeaking=false; stopDuplexMonitor(); setHud(recording?'LISTENING':'IDLE'); status.textContent = 'Voice playback unavailable — browser blocked autoplay'; console.warn('audio playback blocked', error); } }
    async function speakResponse(text) { try { status.textContent = 'Preparing voice…'; const response = await fetch('/api/speech',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})}); const data = await response.json(); if(!response.ok || !data.ok) throw new Error(data.error||'TTS request failed'); await playAudio(data.audio_wav); } catch(error) { status.textContent = `Text ready · voice unavailable: ${error.message}`; } }
    function refreshTimingLabels() { tasks.forEach(task => { const card = document.getElementById('activity-' + task.id); const timing = card && card.querySelector('[data-timing]'); if (timing) timing.textContent = timingText(task); }); }
    function upsertTask(task) { if (!task || !task.id) return; const previous = tasks.get(task.id); tasks.set(task.id, task); let card = document.getElementById('activity-' + task.id); if (!card) { card = document.createElement('div'); card.id = 'activity-' + task.id; activity.prepend(card); } const wasOpen = Boolean(card.querySelector('details.activity-log')?.open); const events = task.events || []; const latest = events.slice(-1)[0] || {}; const eventMarkup = events.map(event => '<div class="activity-event"><div class="activity-event-head">' + esc(formatClock(event.at) + ' · ' + (event.status || 'stage').toUpperCase() + ' · ' + (event.title || 'STAGE')) + '</div><div class="activity-event-function">function: ' + esc(activityFunction({events:[event], stage:event.title || ''})) + '</div><div class="activity-event-detail">' + esc(event.detail || 'No detail reported') + '</div></div>').join(''); card.className = 'activity-card ' + task.status; const badge = task.lane === 'background' ? 'BACKGROUND' : 'FOREGROUND'; card.innerHTML = '<div class="activity-head"><span class="activity-dot"></span><span class="activity-title">' + esc(latest.title || task.stage || 'DU-ME 4 WORK') + '</span><span class="activity-badge">' + badge + '</span></div><div class="activity-detail">' + esc(latest.detail || 'Waiting') + '</div><div class="activity-timing" data-timing>' + timingText(task) + '</div><div class="activity-prompt">' + esc(task.prompt) + '</div><details class="activity-log"' + (wasOpen ? ' open' : '') + '><summary>Thinking / tool activity · ' + events.length + ' updates</summary><div class="activity-events">' + eventMarkup + '</div></details>'; const empty = document.getElementById('activity-empty'); if (empty) empty.style.display = 'none'; if (task.status === 'completed' && !renderedResponses.has(task.id)) { renderedResponses.add(task.id); if (task.response) { addMessage('assistant', task.response, task.id, task.market && task.market.source_url, task.created_at, task.elapsed_ms, task.sources); speakResponse(task.response); } } if (task.status === 'failed' && !renderedResponses.has(task.id)) { renderedResponses.add(task.id); addError(task.error || 'Task failed'); status.textContent = 'Task failed'; } updateHudFromTasks(); }
    function clearStaleTasks(serverTasks) { const liveIds = new Set((serverTasks || []).map(task => task && task.id).filter(Boolean)); let removed = false; [...tasks.keys()].forEach(id => { if (liveIds.has(id)) return; const card = document.getElementById('activity-' + id); if (card) card.remove(); tasks.delete(id); renderedResponses.delete(id); removed = true; }); if (removed) { const empty = document.getElementById('activity-empty'); if (empty && !liveIds.size) empty.style.display = 'block'; updateHudFromTasks(); } }
    async function refreshTasks(){try{const response=await fetch('/api/tasks');const data=await response.json();if(data.ok){const serverTasks=data.tasks||[];clearStaleTasks(serverTasks);serverTasks.forEach(upsertTask);}refreshTimingLabels();}catch(_){}}
    function activateNav(id) { document.querySelectorAll('.nav-item').forEach(item => item.classList.toggle('active', item.id === id)); }
    async function loadWorkspace(path) {
      const requested = path || workspacePath.value || '.'; workspaceStatus.textContent = 'Loading project files…';
      try {
        const response = await fetch('/api/workspace?path=' + encodeURIComponent(requested), {cache:'no-store'}); const data = await response.json();
        if (!response.ok || !data.ok) throw new Error(data.error || 'Workspace could not be loaded');
        const workspace = data.workspace; workspacePath.value = workspace.browse_path || '.'; workspaceRoot.textContent = 'Active folder: ' + workspace.active_root; workspaceBrowse.textContent = 'Browsing: ' + (workspace.browse_path || '.');
        workspaceEntries.innerHTML = '';
        if (!workspace.entries.length) { workspaceEntries.innerHTML = '<div style="padding:12px;color:#7e8d9f;font-size:10px;">No visible files or folders here.</div>'; }
        workspace.entries.forEach(entry => { const button = document.createElement('button'); button.type = 'button'; button.className = 'workspace-entry ' + entry.kind; button.textContent = (entry.kind === 'directory' ? '▸ ' : '• ') + entry.name; button.title = entry.path; if (entry.kind === 'directory') button.addEventListener('click', () => loadWorkspace(entry.path)); else button.addEventListener('click', () => previewWorkspaceFile(entry.path)); workspaceEntries.append(button); });
        workspaceStatus.textContent = 'Project scope enforced · ' + workspace.entries.length + ' visible entries';
      } catch (error) { workspaceStatus.textContent = error.message; }
    }
    async function previewWorkspaceFile(path) {
      workspaceStatus.textContent = 'Reading ' + path + '…';
      try { const response = await fetch('/api/workspace/file?path=' + encodeURIComponent(path), {cache:'no-store'}); const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'File preview failed'); workspacePreview.textContent = data.file.content; workspaceStatus.textContent = data.file.path; }
      catch (error) { workspacePreview.textContent = ''; workspaceStatus.textContent = error.message; }
    }
    function openWorkspace() { activateNav('files-tools-nav'); workspaceOverlay.hidden = false; loadWorkspace(workspacePath.value || '.'); }
    function closeWorkspace() { workspaceOverlay.hidden = true; activateNav('conversation-nav'); }
    document.getElementById('files-tools-nav').addEventListener('click', openWorkspace);
    document.getElementById('conversation-nav').addEventListener('click', closeWorkspace);
    document.getElementById('background-nav').addEventListener('click', () => { closeWorkspace(); document.querySelector('.activity-panel').scrollIntoView({behavior:'smooth', block:'nearest'}); });
    document.getElementById('workspace-close').addEventListener('click', closeWorkspace);
    document.getElementById('workspace-refresh').addEventListener('click', () => loadWorkspace(workspacePath.value || '.'));
    document.getElementById('workspace-set').addEventListener('click', async () => {
      const path = workspacePath.value.trim() || '.'; workspaceStatus.textContent = 'Changing working directory…';
      try { const response = await fetch('/api/workspace', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({path})}); const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'Working directory change failed'); workspaceStatus.textContent = 'Working directory set. Conversation and tools are now scoped to this folder.'; workspacePath.value = data.workspace.active_path || '.'; await loadWorkspace(workspacePath.value); await healthCheck(); }
      catch (error) { workspaceStatus.textContent = error.message; }
    });
    workspacePath.addEventListener('keydown', event => { if (event.key === 'Enter') { event.preventDefault(); loadWorkspace(workspacePath.value || '.'); } });
    workspaceOverlay.addEventListener('click', event => { if (event.target === workspaceOverlay) closeWorkspace(); });
    document.addEventListener('keydown', event => { if (event.key === 'Escape' && !workspaceOverlay.hidden) closeWorkspace(); });
    async function sendText(text){const value=text.trim();if(!value)return;const submittedAt=new Date().toISOString();addMessage('user',value,null,null,submittedAt);prompt.value='';resizePrompt();setHud('THINKING');status.textContent='Submitting to DU-ME 4…';try{const response=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:value,rag:true})});const data=await response.json();if(!data.ok)throw new Error(data.error||'Request failed');upsertTask(data.task);status.textContent='';}catch(error){addError(error.message);status.textContent='Request failed';}finally{prompt.focus();}}
    async function submitTranscript(text){const value=String(text||'').trim();if(!value)return;prompt.value=value;resizePrompt();await new Promise(resolve=>requestAnimationFrame(resolve));return sendText(value);}
    form.addEventListener('submit',event=>{event.preventDefault();sendText(prompt.value);}); prompt.addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();form.requestSubmit();}}); prompt.addEventListener('input',resizePrompt); function resizePrompt(){prompt.style.height='auto';prompt.style.height=`${Math.min(prompt.scrollHeight,115)}px`;}
    document.querySelectorAll('.prompt-card').forEach(card=>card.addEventListener('click',()=>{prompt.value=card.dataset.prompt;resizePrompt();prompt.focus();}));
    document.getElementById('new-chat').addEventListener('click',async()=>{try{await fetch('/api/reset',{method:'POST',headers:{'Content-Length':'0'}});}catch(_){ }window.location.reload();});
    const restartServiceButton = document.getElementById('restart-service');
    async function waitForServiceRestart() {
      for (let attempt = 0; attempt < 30; attempt++) {
        await new Promise(resolve => setTimeout(resolve, 500));
        try { const response = await fetch('/api/health', {cache:'no-store'}); const data = await response.json(); if (response.ok && data.ok) { window.location.reload(); return; } } catch (_) {}
        status.textContent = 'Waiting for DU-ME 4 service…';
      }
      throw new Error('DU-ME 4 service did not return within 15 seconds');
    }
    restartServiceButton.addEventListener('click', async () => {
      if (!window.confirm('Restart the DU-ME 4 service? The page will reconnect automatically.')) return;
      restartServiceButton.disabled = true; status.textContent = 'Restarting DU-ME 4 service…'; setHud('PROCESSING');
      try { const response = await fetch('/api/restart', {method:'POST', headers:{'Content-Length':'0'}}); const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'Restart request failed'); await waitForServiceRestart(); }
      catch (error) { restartServiceButton.disabled = false; status.textContent = error.message; setHud('OFFLINE'); }
    });
    function floatToPcm(input){const output=new Int16Array(input.length);for(let i=0;i<input.length;i++){const sample=Math.max(-1,Math.min(1,input[i]));output[i]=sample<0?sample*32768:sample*32767;}return output;}
    async function startRecording(){stream=await navigator.mediaDevices.getUserMedia({audio:true});audioContext=new AudioContext({sampleRate:16000});source=audioContext.createMediaStreamSource(stream);processor=audioContext.createScriptProcessor(4096,1,1);audioChunks=[];processor.onaudioprocess=event=>audioChunks.push(floatToPcm(event.inputBuffer.getChannelData(0)));source.connect(processor);processor.connect(audioContext.destination);recording=true;setMicrophoneControl(false);record.classList.add('recording');setHud('LISTENING');status.textContent='Listening…';}
    async function stopRecording(){const sampleRate=audioContext.sampleRate;processor.disconnect();source.disconnect();stream.getTracks().forEach(track=>track.stop());await audioContext.close();const length=audioChunks.reduce((sum,chunk)=>sum+chunk.length,0);const pcm=new Int16Array(length);let offset=0;for(const chunk of audioChunks){pcm.set(chunk,offset);offset+=chunk.length;}recording=false;setMicrophoneControl(true);record.classList.remove('recording');setHud('PROCESSING');status.textContent='Transcribing…';try{const response=await fetch('/api/voice',{method:'POST',headers:{'Content-Type':'application/octet-stream','X-Sample-Rate':String(sampleRate)},body:pcm.buffer});const data=await response.json();if(!data.ok)throw new Error(data.error||'Voice request failed');if(data.transcript)addMessage('user',data.transcript);if(data.response){addMessage('assistant',data.response);await playAudio(data.audio_wav);}status.textContent=data.transcript?'':'No speech detected';setTimeout(()=>{if(![...tasks.values()].some(t=>['queued','running'].includes(t.status)))setHud('IDLE');},2200);}catch(error){addError(error.message);status.textContent='Voice request failed';setHud('OFFLINE');}}
    async function refreshAudioDevices(){if(!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices)return;try{const devices=await navigator.mediaDevices.enumerateDevices();const currentMic=micSelect.value;const currentSpeaker=speakerSelect.value;micSelect.innerHTML='<option value="">Default microphone</option>';speakerSelect.innerHTML='<option value="">Default speaker</option>';let micNumber=1;let speakerNumber=1;devices.forEach(device=>{if(device.kind==='audioinput'){const option=document.createElement('option');option.value=device.deviceId;option.textContent=device.label||('Microphone '+micNumber++);micSelect.append(option);}if(device.kind==='audiooutput'){const option=document.createElement('option');option.value=device.deviceId;option.textContent=device.label||('Speaker '+speakerNumber++);speakerSelect.append(option);}});if([...micSelect.options].some(option=>option.value===currentMic))micSelect.value=currentMic;if([...speakerSelect.options].some(option=>option.value===currentSpeaker))speakerSelect.value=currentSpeaker;}catch(error){console.warn('audio device enumeration failed',error);}}
    async function playAudio(data){if(!data)return;if(currentAudio){currentAudio.pause();currentAudio.src='';}const audio=new Audio(data);currentAudio=audio;audio.preload='auto';if(speakerSelect.value&&typeof audio.setSinkId==='function'){try{await audio.setSinkId(speakerSelect.value);}catch(error){console.warn('speaker selection failed',error);}}audio.addEventListener('ended',()=>{if(currentAudio===audio)currentAudio=null;assistantSpeaking=false;stopDuplexMonitor();if(![...tasks.values()].some(t=>['queued','running'].includes(t.status))&&!recording)setHud('IDLE');},{once:true});try{assistantSpeaking=true;setHud('SPEAKING');await audio.play();}catch(error){if(currentAudio===audio){audio.pause();audio.src='';currentAudio=null;}assistantSpeaking=false;stopDuplexMonitor();setHud(recording?'LISTENING':'IDLE');status.textContent='Voice playback unavailable — browser blocked autoplay';console.warn('audio playback blocked',error);}}
    async function startRecording(){const constraints=micSelect.value?{audio:{deviceId:{exact:micSelect.value}}}:{audio:true};stream=await navigator.mediaDevices.getUserMedia(constraints);await refreshAudioDevices();audioContext=new AudioContext({sampleRate:16000});source=audioContext.createMediaStreamSource(stream);processor=audioContext.createScriptProcessor(4096,1,1);audioChunks=[];processor.onaudioprocess=event=>audioChunks.push(floatToPcm(event.inputBuffer.getChannelData(0)));source.connect(processor);processor.connect(audioContext.destination);recording=true;setMicrophoneControl(false);record.classList.add('recording');setHud('LISTENING');status.textContent='Listening…';}
    async function stopRecording(){const sampleRate=audioContext.sampleRate;processor.disconnect();source.disconnect();stream.getTracks().forEach(track=>track.stop());await audioContext.close();const length=audioChunks.reduce((sum,chunk)=>sum+chunk.length,0);const pcm=new Int16Array(length);let offset=0;for(const chunk of audioChunks){pcm.set(chunk,offset);offset+=chunk.length;}recording=false;setMicrophoneControl(true);record.classList.remove('recording');setHud('PROCESSING');status.textContent='Transcribing…';const submittedAt=new Date().toISOString();try{const response=await fetch('/api/voice',{method:'POST',headers:{'Content-Type':'application/octet-stream','X-Sample-Rate':String(sampleRate)},body:pcm.buffer});const data=await response.json();if(!data.ok)throw new Error(data.error||'Voice request failed');if(data.transcript)addMessage('user',data.transcript,null,null,submittedAt);if(data.response){addMessage('assistant',data.response,null,null,submittedAt);await playAudio(data.audio_wav);}status.textContent=data.transcript?'':'No speech detected';setTimeout(()=>{if(![...tasks.values()].some(t=>['queued','running'].includes(t.status)))setHud('IDLE');},2200);}catch(error){addError(error.message);status.textContent='Voice request failed';setHud('OFFLINE');}}
    micSelect.addEventListener('change',async()=>{try{try{localStorage.setItem('du-me-4-mic',micSelect.value);}catch(_){} if(recording)await stopRecording(); await startRecording();}catch(error){recording=false;setMicrophoneControl(true);record.classList.remove('recording');status.textContent=error.message;setHud('OFFLINE');}});speakerSelect.addEventListener('change',()=>{try{localStorage.setItem('du-me-4-speaker',speakerSelect.value);}catch(_){} status.textContent='Speaker selected: '+(speakerSelect.options[speakerSelect.selectedIndex]?.textContent||'default');});if(navigator.mediaDevices){navigator.mediaDevices.addEventListener?.('devicechange',refreshAudioDevices);}record.addEventListener('click',async()=>{try{if(recording)await stopRecording();else await startRecording();}catch(error){recording=false;setMicrophoneControl(true);record.classList.remove('recording');status.textContent=error.message;setHud('OFFLINE');}});
    async function healthCheck(){try{const response=await fetch('/api/health');const data=await response.json();health.textContent=data.ok?'ready':'offline';modelLabel.textContent=data.model||'ME4 runtime';runtimeLabel.textContent=data.ok?'ME4 runtime online':'ME4 runtime offline';document.getElementById('runtime-dot').style.background=data.ok?'var(--green)':'var(--red)';}catch(_){health.textContent='offline';runtimeLabel.textContent='ME4 runtime offline';setHud('OFFLINE');}}
    function fillLayerSelect(select, layerKey, choices, value) {
      select.innerHTML = '';
      (choices || []).forEach(choice => { const option = document.createElement('option'); option.value = String(choice.value); option.textContent = String(choice.label || choice.value); select.append(option); });
      const add = document.createElement('option'); add.value = addModelChoice; add.textContent = '＋ Add model…'; select.append(add);
      if ([...select.options].some(option => option.value === String(value))) select.value = String(value);
      select.dataset.layerKey = layerKey;
    }
    function openLayerSetup(layerKey) {
      layerSetupKey = layerKey; layerSetupOverlay.hidden = false; layerSetupStatus.textContent = 'Loading setup…';
      const isTts = String(layerKey).toLowerCase() === 'tts';
      layerSetupVoiceWrap.hidden = !isTts; layerSetupVoice.disabled = !isTts; layerSetupVoice.setAttribute('aria-hidden', String(!isTts));
      layerSetupModel.value = ''; layerSetupBaseUrl.value = ''; layerSetupVoice.value = ''; layerSetupApiKey.value = '';
      fetch('/api/layers/setup?layer=' + encodeURIComponent(layerKey), {cache:'no-store'}).then(response => response.json().then(data => ({response, data}))).then(({response, data}) => { if (!response.ok || !data.ok) throw new Error(data.error || 'Layer setup unavailable'); layerSetupTitle.textContent = 'Add model · ' + data.title; layerSetupLayer.textContent = 'Configure this layer without changing the active runtime'; layerSetupStatus.textContent = ''; }).catch(error => { layerSetupStatus.textContent = error.message; });
      layerSetupModel.focus();
    }
    function closeLayerSetup() { layerSetupOverlay.hidden = true; layerSetupForm.reset(); layerSetupVoiceWrap.hidden = true; layerSetupVoice.disabled = true; layerSetupVoice.setAttribute('aria-hidden', 'true'); layerSetupStatus.textContent = ''; }
    function handleLayerChoice(select) { if (select.value === addModelChoice) { openLayerSetup(select.dataset.layerKey); refreshLayers(); } }
    async function refreshLayers() { try { const response = await fetch('/api/layers', {cache:'no-store'}); const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'Layer status unavailable'); const byKey = Object.fromEntries((data.layers || []).map(layer => [layer.key, layer])); fillLayerSelect(layerModel, 'model', byKey.model?.choices, data.current?.model); fillLayerSelect(layerAsr, 'asr', byKey.asr?.choices, data.current?.asr); fillLayerSelect(layerVad, 'vad', byKey.vad?.choices, data.current?.vad); fillLayerSelect(layerTts, 'tts', byKey.tts?.choices, data.current?.tts); layersStatus.textContent = 'Active: ' + String(byKey.asr?.active || 'unknown'); } catch (error) { layersStatus.textContent = 'Layer status unavailable: ' + error.message; } }
    [layerModel, layerAsr, layerVad, layerTts].forEach(select => select.addEventListener('change', () => handleLayerChoice(select)));
    layersToggle.addEventListener('click',()=>{layersPanel.hidden=!layersPanel.hidden;if(!layersPanel.hidden)refreshLayers();}); layersClose.addEventListener('click',()=>{layersPanel.hidden=true;});
    document.getElementById('layer-setup-close').addEventListener('click', closeLayerSetup); document.getElementById('layer-setup-cancel').addEventListener('click', closeLayerSetup); layerSetupOverlay.addEventListener('click', event => { if (event.target === layerSetupOverlay) closeLayerSetup(); });
    layerSetupForm.addEventListener('submit', async event => { event.preventDefault(); const save = document.getElementById('layer-setup-save'); save.disabled = true; layerSetupStatus.textContent = 'Saving model metadata and protected key…'; try { const payload = {layer:layerSetupKey,model:layerSetupModel.value,base_url:layerSetupBaseUrl.value,api_key:layerSetupApiKey.value}; if (layerSetupKey === 'tts') payload.voice = layerSetupVoice.value; const response = await fetch('/api/layers/setup', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}); const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'Model setup failed'); closeLayerSetup(); await refreshLayers(); layersStatus.textContent = 'Added ' + String(data.model?.model || 'model') + ' to ' + layerSetupKey + ' · select it, then Apply layer settings'; } catch (error) { layerSetupStatus.textContent = error.message; } finally { save.disabled = false; } });
    layersApply.addEventListener('click',async()=>{layersApply.disabled=true;layersStatus.textContent='Applying layer settings…';try{const response=await fetch('/api/layers',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:layerModel.value,asr:layerAsr.value,vad:layerVad.value,tts:layerTts.value})});const data=await response.json();if(!response.ok||!data.ok)throw new Error(data.error||'Layer update failed');layersStatus.textContent='Active ASR: '+String((data.current||{}).asr||layerAsr.value);}catch(error){layersStatus.textContent='Layer update failed: '+error.message;}finally{layersApply.disabled=false;}});
    function unescapeMarkdown(value) {
      return String(value ?? '').replace(/\\\*/g, '*').replace(/\\_/g, '_').replace(/\\#/g, '#').replace(/\\\[/g, '[').replace(/\\\]/g, ']').replace(/\\\(/g, '(').replace(/\\\)/g, ')').replace(/\\!/g, '!').replace(/\\-/g, '-').replace(/\\\./g, '.').replace(/\\\\/g, '\\');
    }
    function inlineMarkdown(value) {
      let html = esc(unescapeMarkdown(value));
      const tick = String.fromCharCode(96);
      html = html.replace(new RegExp(tick + '([^' + tick + '\\n]+)' + tick, 'g'), '<code>$1</code>');
      html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
      html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
      html = html.replace(/__(.+?)__/g, '<strong>$1</strong>');
      html = html.replace(/~~(.+?)~~/g, '<del>$1</del>');
      html = html.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
      html = html.replace(/_([^_\n]+)_/g, '<em>$1</em>');
      return html;
    }
    function renderMarkdown(value) {
      const lines = unescapeMarkdown(value).replace(/\r\n?/g, '\n').split('\n');
      const fence = String.fromCharCode(96).repeat(3);
      let html = ''; let inCode = false; let codeLines = []; let listType = '';
      function closeList() { if (listType) { html += '</' + listType + '>'; listType = ''; } }
      lines.forEach(line => {
        if (line.startsWith(fence)) {
          if (inCode) { html += '<pre><code>' + esc(codeLines.join('\n')) + '</code></pre>'; codeLines = []; inCode = false; }
          else { closeList(); inCode = true; }
          return;
        }
        if (inCode) { codeLines.push(line); return; }
        if (!line.trim()) { closeList(); return; }
        const heading = line.match(/^(#{1,6})\s+(.+)$/);
        if (heading) { closeList(); const level = heading[1].length; html += '<h' + level + '>' + inlineMarkdown(heading[2]) + '</h' + level + '>'; return; }
        const bullet = line.match(/^\s*[-*+]\s+(.+)$/);
        if (bullet) { if (listType !== 'ul') { closeList(); html += '<ul>'; listType = 'ul'; } html += '<li>' + inlineMarkdown(bullet[1]) + '</li>'; return; }
        const ordered = line.match(/^\s*\d+[.)]\s+(.+)$/);
        if (ordered) { if (listType !== 'ol') { closeList(); html += '<ol>'; listType = 'ol'; } html += '<li>' + inlineMarkdown(ordered[1]) + '</li>'; return; }
        const quote = line.match(/^\s*>\s?(.*)$/);
        if (quote) { closeList(); html += '<blockquote>' + inlineMarkdown(quote[1]) + '</blockquote>'; return; }
        closeList(); html += '<p>' + inlineMarkdown(line) + '</p>';
      });
      if (inCode) html += '<pre><code>' + esc(codeLines.join('\n')) + '</code></pre>';
      closeList();
      return html || '<p></p>';
    }
    function addMessage(kind, text, taskId, sourceUrl, timestamp, elapsedMs, sources) {
      if (welcome) welcome.style.display = 'none';
      const row = document.createElement('div'); row.className = 'message-row ' + kind;
      if (taskId) row.dataset.taskId = taskId;
      const avatar = document.createElement('div'); avatar.className = 'avatar ' + kind; avatar.textContent = kind === 'user' ? 'You' : '✦';
      const body = document.createElement('div'); body.className = 'message-body';
      const meta = document.createElement('div'); meta.className = 'message-meta';
      const label = kind === 'user' ? 'You' : 'DU-ME 4';
      meta.textContent = label + ' · ' + formatClock(timestamp) + (elapsedMs != null ? ' · elapsed ' + formatElapsed(elapsedMs) : '');
      body.append(meta);
      const content = document.createElement('div'); content.className = 'message-content';
      if (kind === 'assistant') content.innerHTML = renderMarkdown(text); else content.textContent = text;
      body.append(content);
      const links = Array.isArray(sources) && sources.length ? sources : (sourceUrl ? [{title:'Open source', url:sourceUrl}] : []);
      links.slice(0, 8).forEach(item => { if (!item || !/^https?:\/\//i.test(String(item.url || ''))) return; const source = document.createElement('a'); source.href = String(item.url); source.target = '_blank'; source.rel = 'noopener noreferrer'; source.textContent = String(item.title || 'Open source'); source.style.cssText = 'display:block;margin-top:7px;color:#9bbcf0;font-size:10px;'; body.append(source); });
      if (kind === 'user') row.append(body, avatar); else row.append(avatar, body);
      conversation.append(row); row.scrollIntoView({behavior:'smooth', block:'end'}); return row;
    }

    let duplexMonitorContext = null; let duplexMonitorStream = null; let duplexAnalyser = null; let duplexMonitorFrame = 0;
    let assistantSpeaking = false;
    function stopDuplexMonitor() {
      if (duplexMonitorFrame) cancelAnimationFrame(duplexMonitorFrame);
      duplexMonitorFrame = 0; duplexAnalyser = null;
      if (duplexMonitorStream) duplexMonitorStream.getTracks().forEach(track => track.stop());
      duplexMonitorStream = null;
      if (duplexMonitorContext) { duplexMonitorContext.close().catch(() => {}); duplexMonitorContext = null; }
    }
    function stopPlayback(reason) {
      if (currentAudio) { currentAudio.pause(); currentAudio.src = ''; currentAudio = null; }
      assistantSpeaking = false;
      stopDuplexMonitor();
      if (reason) { orbFlashUntil = performance.now() + 600; status.textContent = reason; setHud('IDLE'); }
    }
    async function startDuplexMonitor() {
      if (duplexMonitorStream || microphoneMuted || piMicSelected() || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
      try {
        const audio = {echoCancellation:true, noiseSuppression:true, autoGainControl:true};
        const selectedBrowserMic = browserMicId();
        if (selectedBrowserMic) audio.deviceId = {exact: selectedBrowserMic};
        duplexMonitorStream = await navigator.mediaDevices.getUserMedia({audio});
        duplexMonitorContext = new AudioContext();
        const sourceNode = duplexMonitorContext.createMediaStreamSource(duplexMonitorStream);
        duplexAnalyser = duplexMonitorContext.createAnalyser(); duplexAnalyser.fftSize = 1024; sourceNode.connect(duplexAnalyser);
        const samples = new Uint8Array(duplexAnalyser.fftSize); let baseline = 0.008; let loudFrames = 0; const warmupUntil = performance.now() + 650;
        const sample = () => {
          if (!duplexAnalyser) return;
          duplexAnalyser.getByteTimeDomainData(samples); let sum = 0;
          for (let i = 0; i < samples.length; i++) { const delta = (samples[i] - 128) / 128; sum += delta * delta; }
          const rms = Math.sqrt(sum / samples.length);
          if (performance.now() < warmupUntil) { baseline = baseline * 0.9 + rms * 0.1; loudFrames = 0; duplexMonitorFrame = requestAnimationFrame(sample); return; }
          // Keep this lower than the old hard 0.10 floor: laptop mics often
          // deliver conversational speech around 0.04–0.08 after echo
          // cancellation. The separate monitor is only active during TTS.
          const speechThreshold = Math.max(0.035, baseline * 4 + 0.018);
          if (rms > speechThreshold) loudFrames += 1; else loudFrames = Math.max(0, loudFrames - 1);
          if (rms < speechThreshold) baseline = baseline * 0.98 + rms * 0.02;
          if (loudFrames >= 5) {
            stopPlayback('Playback interrupted by microphone activity');
            // Barge-in becomes a real duplex turn: once echo-cancelled user
            // speech is detected, immediately capture the interruption for
            // ASR instead of requiring a second button press.
            if (!recording) startRecording().catch(error => { status.textContent = error.message; setHud('OFFLINE'); });
            return;
          }
          duplexMonitorFrame = requestAnimationFrame(sample);
        };
        sample();
      } catch (_) {
        status.textContent = 'Voice playback active · barge-in monitor unavailable';
      }
    }
    function dataUrlBytes(data) { const comma = String(data).indexOf(','); const encoded = comma >= 0 ? String(data).slice(comma + 1) : String(data); const binary = atob(encoded); const bytes = new Uint8Array(binary.length); for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i); return bytes; }
    async function playAudio(data) {
      if (!data) return; stopPlayback();
      if (String(speakerSelect.value || '').startsWith('pi-output:')) {
        try {
          const response = await fetch('/api/pi-audio/play', {method:'POST', headers:{'Content-Type':'audio/wav', 'X-Audio-Device':String(speakerSelect.value).slice(10)}, body:dataUrlBytes(data)});
          const result = await response.json(); if (!response.ok || !result.ok) throw new Error(result.error || 'Pi speaker playback failed');
          assistantSpeaking = true; setHud('SPEAKING'); const duration = Math.max(0.25, Number(result.duration_s || 0));
          window.setTimeout(() => { assistantSpeaking = false; stopDuplexMonitor(); if (![...tasks.values()].some(t => ['queued','running'].includes(t.status)) && !recording) setHud('IDLE'); }, duration * 1000 + 100);
        } catch (error) { status.textContent = 'Pi speaker unavailable · ' + error.message; }
        return;
      }
      assistantSpeaking = true; const audio = new Audio(data); currentAudio = audio; audio.preload = 'auto';
      if (speakerSelect.value && typeof audio.setSinkId === 'function') { try { await audio.setSinkId(speakerSelect.value); } catch (_) {} }
      audio.addEventListener('ended', () => { if (currentAudio === audio) currentAudio = null; assistantSpeaking = false; stopDuplexMonitor(); if (![...tasks.values()].some(t => ['queued','running'].includes(t.status)) && !recording) setHud('IDLE'); }, {once:true});
      try { setHud('SPEAKING'); await audio.play(); await startDuplexMonitor(); }
      catch (_) { if (currentAudio === audio) { audio.pause(); audio.src = ''; currentAudio = null; } assistantSpeaking = false; stopDuplexMonitor(); setHud(recording ? 'LISTENING' : 'IDLE'); status.textContent = 'Voice playback unavailable · browser blocked autoplay'; }
    }
    async function startRecording() {
      stopPlayback(); const audio = micSelect.value ? {deviceId:{exact:micSelect.value}, echoCancellation:true, noiseSuppression:true, autoGainControl:true} : {echoCancellation:true, noiseSuppression:true, autoGainControl:true};
      stream = await navigator.mediaDevices.getUserMedia({audio}); await refreshAudioDevices(); audioContext = new AudioContext({sampleRate:16000}); source = audioContext.createMediaStreamSource(stream); processor = audioContext.createScriptProcessor(4096,1,1); audioChunks = [];
      processor.onaudioprocess = event => audioChunks.push(floatToPcm(event.inputBuffer.getChannelData(0))); source.connect(processor); processor.connect(audioContext.destination); recording = true; setMicrophoneControl(false); record.classList.add('recording'); setHud('LISTENING'); status.textContent = 'Listening…';
    }

    // The browser microphone and the Pi microphone are separate input paths.
    // Browser input is captured locally and uploaded as one turn; Pi input is
    // captured by the service and polled as completed VAD/ASR turns.
    let piMicActive = false; let piMicPolling = false; let lastVoiceError = ''; let lastVoiceErrorAt = 0; let piLastVadActive = false; let piPendingTranscript = ''; let piTranscriptSubmitted = false;
    let browserSpeechStarted = false; let browserSilenceMs = 0; let browserNoiseFloor = 0.006;
    let browserPreRoll = []; let browserTurnQueue = []; let browserTurnBusy = false; let browserTurnAbort = null; let browserVoiceGeneration = 0;
    let browserPartialBusy = false; let browserPartialAbort = null; let browserPartialLastMs = 0; let browserSpeechTurnId = 0; let browserLatestPartialTranscript = '';
    const browserVadSilenceMs = 3000; const browserVadMinSpeechMs = 220; const browserPartialIntervalMs = 2000; const browserPartialWindowMs = 7000; const browserVoiceRequestTimeoutMs = 45000;
    function piMicSelected() { return String(micSelect.value || '').startsWith('pi:'); }
    function browserMicId() { const value = String(micSelect.value || ''); return value.startsWith('browser:') ? value.slice(8) : ''; }
    function cancelBrowserTurns() {
      browserVoiceGeneration += 1;
      browserTurnQueue = [];
      if (browserTurnAbort) browserTurnAbort.abort();
      if (browserPartialAbort) browserPartialAbort.abort();
      resetBrowserVad();
    }
    function selectableAudioLabel(label, direction) {
      const value = String(label || '').toLowerCase();
      if (!value) return true;
      const virtual = ['virtual', 'stereo mix', 'noise-cancelling', 'noise cancelling', 'intelligo vac', 'fxsound', 'sound mapper', 'capture driver', 'communications', 'default -'];
      if (virtual.some(marker => value.includes(marker))) return false;
      if (direction === 'input') return !value.includes('speaker') && !value.includes('output');
      return !['microphone', 'mic', 'input', 'stereo mix'].some(marker => value.includes(marker));
    }
    async function refreshAudioDevices() {
      const currentMic = micSelect.value; const currentSpeaker = speakerSelect.value;
      const savedSpeaker = (() => { try { return localStorage.getItem('du-me-4-speaker') || ''; } catch (_) { return ''; } })();
      // Keep the browser side intentionally compact: the Pi inventory below is
      // authoritative for the physical Fifine/USB devices. Enumerating every
      // browser audio endpoint exposed virtual mixers, TTS sinks, and stale
      // aliases as selectable hardware.
      micSelect.innerHTML = '<option value="browser">Laptop default microphone</option>';
      speakerSelect.innerHTML = '<option value="">Laptop default speaker</option>';
      try {
        const response = await fetch('/api/pi-audio/devices'); const data = await response.json();
        if (data.ok) {
          (data.devices?.inputs || []).forEach(device => { const option = document.createElement('option'); option.value = 'pi:' + String(device.id); option.textContent = 'Pi microphone · ' + String(device.name) + (device.default ? ' (default)' : ''); option.dataset.piDevice = '1'; micSelect.append(option); });
          (data.devices?.outputs || []).forEach(device => { const option = document.createElement('option'); option.value = 'pi-output:' + String(device.id); const name = String(device.name); const label = /usb audio/i.test(name) ? 'Pi USB speaker · ' : 'Pi speaker · '; option.textContent = label + name + (device.default ? ' (default)' : ''); option.dataset.piDevice = '1'; speakerSelect.append(option); });
        }
      } catch (error) { console.warn('Pi audio device enumeration failed', error); }
      const savedMic = (() => { try { return localStorage.getItem('du-me-4-mic') || ''; } catch (_) { return ''; } })();
      if (!audioSourceInitialized) {
        const preferred = savedMic && [...micSelect.options].some(option => option.value === savedMic) ? savedMic : 'browser';
        micSelect.value = preferred; audioSourceInitialized = true;
      }
      else if ([...micSelect.options].some(option => option.value === currentMic)) micSelect.value = currentMic;
      else if ([...micSelect.options].some(option => option.value === 'browser')) micSelect.value = 'browser';
      if ([...speakerSelect.options].some(option => option.value === currentSpeaker)) speakerSelect.value = currentSpeaker;
      else if ([...speakerSelect.options].some(option => option.value === savedSpeaker)) speakerSelect.value = savedSpeaker;
    }
    async function connectPiAudio() {
      connectPiAudioButton.disabled = true;
      audioRouteStatus.textContent = 'Connecting Pi microphone and speaker…';
      try {
        await refreshAudioDevices();
        const piMicOptions = [...micSelect.options].filter(option => option.value.startsWith('pi:'));
        const piSpeakerOptions = [...speakerSelect.options].filter(option => option.value.startsWith('pi-output:'));
        const fifine = piMicOptions.find(option => option.textContent.toLowerCase().includes('fifine'));
        const mic = fifine || piMicOptions[0];
        const speaker = piSpeakerOptions[0];
        if (!mic || !speaker) throw new Error('Pi microphone or speaker is not available');
        micSelect.value = mic.value;
        speakerSelect.value = speaker.value;
        try { localStorage.setItem('du-me-4-mic', mic.value); localStorage.setItem('du-me-4-speaker', speaker.value); } catch (_) {}
        if (recording && !piMicActive) await stopRecording();
        if (!piMicActive) await startPiMicrophone();
        audioRouteStatus.textContent = 'Pi audio connected · ' + mic.textContent + ' → ' + speaker.textContent;
        status.textContent = 'Pi audio connected; DU-ME 4 will speak through the Pi speaker.';
      } catch (error) {
        audioRouteStatus.textContent = 'Pi audio unavailable · ' + error.message;
        status.textContent = 'Pi audio connection failed';
      } finally { connectPiAudioButton.disabled = false; }
    }
    function microphoneIcon(muted) {
      const slash = muted ? '<path d="M4 4l16 16"></path>' : '';
      return `<svg class="mic-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"></rect><path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"></path>${slash}</svg>`;
    }
    function setMicrophoneControl(muted) {
      microphoneMuted = Boolean(muted);
      if (microphoneMuted) stopDuplexMonitor();
      else if (assistantSpeaking) startDuplexMonitor().catch(() => {});
      const label = muted ? 'Unmute microphone' : 'Mute microphone';
      record.title = label;
      record.setAttribute('aria-label', label);
      record.innerHTML = microphoneIcon(muted);
      updateAudioSignal();
    }
    async function startPiMicrophone() {
      stopPlayback(); const selected = String(micSelect.value || ''); const device = selected === 'pi:default' ? null : selected.slice(3);
      const response = await fetch('/api/pi-mic/start', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({device})});
      const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'Pi microphone could not start');
      setLiveTranscript(''); piLastVadActive = false; piPendingTranscript = ''; piTranscriptSubmitted = false; piMicActive = true; recording = true; setMicrophoneControl(false); record.classList.add('recording'); setHud('LISTENING'); status.textContent = 'Listening on Pi microphone…';
    }
    function setLiveTranscript(text) { if (!liveTranscript) return; const value = String(text || '').trim(); liveTranscript.hidden = !value; liveTranscript.textContent = value ? 'Live transcript · ' + value : ''; }
    function resetBrowserVad(clearPartial) { browserSpeechTurnId += 1; browserSpeechStarted = false; browserSilenceMs = 0; browserNoiseFloor = 0.006; browserPreRoll = []; audioChunks = []; browserPartialLastMs = 0; if (clearPartial !== false) { browserLatestPartialTranscript = ''; setLiveTranscript(''); } }
    function pcmRms(input) { if (!input || !input.length) return 0; let sum = 0; for (let i = 0; i < input.length; i++) sum += input[i] * input[i]; return Math.sqrt(sum / input.length); }
    function pcmDurationMs(chunks, sampleRate) { return chunks.reduce((sum, chunk) => sum + chunk.length, 0) * 1000 / Math.max(1, sampleRate); }
    function pcmChunksToInt16(chunks) { const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0); const pcm = new Int16Array(length); let offset = 0; for (const chunk of chunks) { pcm.set(chunk, offset); offset += chunk.length; } return pcm; }
    function pcmTail(chunks, sampleRate, windowMs) { const maxSamples = Math.max(1, Math.round(sampleRate * windowMs / 1000)); const selected = []; let remaining = maxSamples; for (let index = chunks.length - 1; index >= 0 && remaining > 0; index -= 1) { const chunk = chunks[index]; if (chunk.length <= remaining) { selected.unshift(chunk); remaining -= chunk.length; } else { selected.unshift(chunk.slice(chunk.length - remaining)); remaining = 0; } } return selected; }
    function queueBrowserTurn(chunks, sampleRate, partialTranscript) {
      if (!chunks || !chunks.length || pcmDurationMs(chunks, sampleRate) < browserVadMinSpeechMs) return;
      const pcm = pcmChunksToInt16(chunks);
      let peak = 0; let sum = 0;
      for (let i = 0; i < pcm.length; i++) { const value = Math.abs(pcm[i]); peak = Math.max(peak, value); sum += pcm[i] * pcm[i]; }
      const rms = pcm.length ? Math.sqrt(sum / pcm.length) : 0;
      if (peak < 160 && rms < 45) { status.textContent = 'No usable microphone signal · check the selected microphone'; return; }
      browserTurnQueue.push({pcm, sampleRate, partialTranscript:String(partialTranscript || '').trim(), submittedAt:new Date().toISOString(), generation:browserVoiceGeneration}); processBrowserTurnQueue();
    }
    async function processBrowserTurnQueue() {
      if (browserTurnBusy) return; browserTurnBusy = true;
      try {
        while (browserTurnQueue.length) {
          const turn = browserTurnQueue.shift();
          if (!turn || turn.generation !== browserVoiceGeneration) continue;
          status.textContent = 'Transcribing voice turn…';
          const controller = new AbortController(); browserTurnAbort = controller;
          let timedOut = false; const timeoutId = window.setTimeout(() => { timedOut = true; controller.abort(); }, browserVoiceRequestTimeoutMs);
          try {
            const response = await fetch('/api/voice/transcribe', {method:'POST', headers:{'Content-Type':'application/octet-stream','X-Sample-Rate':String(turn.sampleRate)}, body:turn.pcm.buffer, signal:controller.signal});
            const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'Voice request failed');
            // Mute/pause can race the final network response. The server may
            // finish work that was already in flight, but a stale turn must
            // never become a new chat message or start delayed TTS playback.
            if (turn.generation !== browserVoiceGeneration) continue;
            if (data.transcript) { setLiveTranscript(''); await submitTranscript(data.transcript); }
            if (data.voice_diagnostic?.reason === 'near_silence') status.textContent = 'No usable microphone signal · check the selected microphone';
            else if (!data.transcript) status.textContent = 'No speech detected';
          } catch (error) {
            if (turn.generation === browserVoiceGeneration) {
              if (timedOut && turn.partialTranscript) {
                setLiveTranscript('');
                await submitTranscript(turn.partialTranscript);
                status.textContent = 'Voice transcription timed out · submitted latest partial transcript';
              } else {
                const message = timedOut ? `Voice transcription timed out after ${Math.round(browserVoiceRequestTimeoutMs / 1000)}s` : error.message;
                if (error.name !== 'AbortError' || timedOut) addError(message);
                status.textContent = message;
              }
            }
          }
          finally { window.clearTimeout(timeoutId); if (browserTurnAbort === controller) browserTurnAbort = null; }
        }
      } finally { browserTurnBusy = false; if (recording && !piMicActive) { setHud('LISTENING'); status.textContent = 'Live listening…'; } }
    }
    async function requestBrowserPartialTranscript(sampleRate) {
      if (!browserSpeechStarted || browserPartialBusy) return;
      const speechDurationMs = pcmDurationMs(audioChunks, sampleRate);
      if (speechDurationMs - browserPartialLastMs < browserPartialIntervalMs) return;
      const pcm = pcmChunksToInt16(pcmTail(audioChunks, sampleRate, browserPartialWindowMs));
      if (!pcm.length) return;
      browserPartialLastMs = speechDurationMs; browserPartialBusy = true;
      const generation = browserVoiceGeneration; const turnId = browserSpeechTurnId; const controller = new AbortController(); browserPartialAbort = controller;
      try {
        const response = await fetch('/api/voice/partial', {method:'POST', headers:{'Content-Type':'application/octet-stream','X-Sample-Rate':String(sampleRate)}, body:pcm.buffer, signal:controller.signal});
        const data = await response.json();
        if (response.ok && data.ok && data.transcript && generation === browserVoiceGeneration && turnId === browserSpeechTurnId && browserSpeechStarted) { browserLatestPartialTranscript = String(data.transcript).trim(); setLiveTranscript(browserLatestPartialTranscript); }
      } catch (_) {
        // Partial ASR is advisory. Final VAD-bounded transcription remains authoritative.
      } finally { browserPartialBusy = false; if (browserPartialAbort === controller) browserPartialAbort = null; }
    }
    function processBrowserAudio(input) {
      const chunk = floatToPcm(input); const sampleRate = audioContext ? audioContext.sampleRate : 16000; const durationMs = chunk.length * 1000 / Math.max(1, sampleRate); const rms = pcmRms(input); updateInputLevel(Math.min(1, rms * 5), rms);
      if (assistantSpeaking) return;
      const vadThresholds = browserVadThresholds(); const startThreshold = vadThresholds.start; const endThreshold = vadThresholds.end;
      if (!browserSpeechStarted) {
        browserNoiseFloor = browserNoiseFloor * 0.96 + rms * 0.04;
        browserPreRoll.push(chunk); if (browserPreRoll.length > 3) browserPreRoll.shift();
        if (rms >= startThreshold) { setLiveTranscript(''); browserLatestPartialTranscript = ''; browserSpeechStarted = true; browserSilenceMs = 0; audioChunks = browserPreRoll.slice(); browserPreRoll = []; status.textContent = 'Speech detected…'; }
        return;
      }
      audioChunks.push(chunk);
      if (rms < endThreshold) browserSilenceMs += durationMs; else { browserSilenceMs = 0; browserNoiseFloor = browserNoiseFloor * 0.995 + rms * 0.005; }
      const speechDurationMs = pcmDurationMs(audioChunks, sampleRate);
      if (browserSpeechStarted) status.textContent = `Speech detected… ${Math.round(speechDurationMs / 1000)}s`;
      requestBrowserPartialTranscript(sampleRate);
      if (browserSilenceMs >= browserVadSilenceMs) { const turn = audioChunks.slice(); const partialTranscript = browserLatestPartialTranscript; resetBrowserVad(false); queueBrowserTurn(turn, sampleRate, partialTranscript); }
    }
    async function stopPiMicrophone() {
      const response = await fetch('/api/pi-mic/stop', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'}); const data = await response.json();
      if (!response.ok || !data.ok) throw new Error(data.error || 'Pi microphone could not stop');
      piMicActive = false; recording = false; setMicrophoneControl(true); record.classList.remove('recording'); setHud('PROCESSING'); status.textContent = 'Microphone muted · finishing pending turn…'; await pollPiMicResult();
      setTimeout(() => { if (!piMicActive && ![...tasks.values()].some(t => ['queued','running'].includes(t.status))) setHud('IDLE'); }, 2200);
    }
    async function pollPiMicResult() {
      if (piMicPolling) return; piMicPolling = true;
      try {
        const response = await fetch('/api/pi-mic/result'); const data = await response.json(); let transcriptSubmitted = false;
        if (data.result) {
          const result = data.result;
          if (result.error) { if (result.error !== lastVoiceError) { addError(result.error); lastVoiceError = result.error; lastVoiceErrorAt = Date.now(); } status.textContent = 'Voice transcription failed — still listening'; }
          if (result.transcript) {
            transcriptSubmitted = true;
            if (!piTranscriptSubmitted) { setLiveTranscript(''); lastVoiceError = ''; lastVoiceErrorAt = 0; await submitTranscript(result.transcript); piTranscriptSubmitted = true; piPendingTranscript = ''; }
          }
          if (result.response && !transcriptSubmitted && !piTranscriptSubmitted) { addMessage('assistant', result.response, null, null, new Date().toISOString()); await playAudio(result.audio_wav); }
        }
        const stateResponse = await fetch('/api/pi-mic/state'); const stateData = await stateResponse.json();
        const state = stateData.state || {}; const stateVadActive = Boolean(state.vad_active); const latestPartial = String(state.partial_transcript || '').trim(); const rms = Number(state.last_rms || 0); const peak = Number(state.last_peak || 0); updateInputLevel(Math.max(Math.min(1, Math.max(0, rms - 80) / 2400), Math.min(1, peak / 12000)), rms / 32768);
        if (stateVadActive && !piLastVadActive) { piPendingTranscript = ''; piTranscriptSubmitted = false; }
        if (latestPartial) { piPendingTranscript = latestPartial; setLiveTranscript(latestPartial); } else if (piMicActive || !stateVadActive) setLiveTranscript('');
        if (!transcriptSubmitted && piLastVadActive && !stateVadActive && piPendingTranscript && !piTranscriptSubmitted) { const fallback = piPendingTranscript; piPendingTranscript = ''; piTranscriptSubmitted = true; setLiveTranscript(''); await submitTranscript(fallback); }
        piLastVadActive = stateVadActive;
        if (currentAudio && stateVadActive) stopPlayback('Playback interrupted by microphone activity');
        if (state.error) { status.textContent = 'Pi microphone error: ' + state.error; setHud('OFFLINE'); }
        else if (state.turn_error) { status.textContent = 'Voice turn error: ' + state.turn_error + (piMicActive ? ' · still listening' : ''); setHud(piMicActive ? 'LISTENING' : 'OFFLINE'); }
        else if (piMicActive && state.running) { status.textContent = (stateVadActive ? 'Speech detected · ' : 'Pi microphone active · ') + Number(state.captured_frames || 0) + ' frames · RMS ' + rms.toFixed(0); }
      } catch (error) { if (piMicActive) status.textContent = 'Pi microphone connection failed: ' + error.message; }
      finally { piMicPolling = false; }
    }
    async function startRecording() {
      cancelBrowserTurns();
      if (piMicSelected()) { await startPiMicrophone(); return; }
      if (!window.isSecureContext && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') throw new Error('Laptop microphone requires HTTPS or a secure browser origin');
      stopPlayback(); const id = browserMicId(); const audio = id ? {deviceId:{exact:id}, echoCancellation:true, noiseSuppression:true, autoGainControl:true} : {echoCancellation:true, noiseSuppression:true, autoGainControl:true};
      stream = await navigator.mediaDevices.getUserMedia({audio}); await refreshAudioDevices(); resetBrowserVad(); audioContext = new AudioContext({sampleRate:16000}); source = audioContext.createMediaStreamSource(stream); processor = audioContext.createScriptProcessor(4096,1,1);
      processor.onaudioprocess = event => { if (recording && !piMicActive) processBrowserAudio(event.inputBuffer.getChannelData(0)); }; source.connect(processor); processor.connect(audioContext.destination); recording = true; setMicrophoneControl(false); record.classList.add('recording'); setHud('LISTENING'); status.textContent = 'Live listening on laptop microphone…';
    }
    async function stopRecording() {
      if (piMicActive) { await stopPiMicrophone(); return; }
      cancelBrowserTurns();
      if (!audioContext || !processor || !source || !stream) { recording = false; setMicrophoneControl(true); record.classList.remove('recording'); setHud('IDLE'); status.textContent = 'Microphone muted'; return; }
      processor.disconnect(); source.disconnect(); stream.getTracks().forEach(track => track.stop()); await audioContext.close(); recording = false; setMicrophoneControl(true); record.classList.remove('recording'); setHud('IDLE'); status.textContent = 'Microphone muted · pending voice turns canceled';
    }

    async function refreshPermissions() { try { const response = await fetch('/api/permissions', {cache:'no-store'}); const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'Permission settings unavailable'); permissionSelect.innerHTML = ''; (data.choices || []).forEach(choice => { const option = document.createElement('option'); option.value = String(choice.value); option.textContent = String(choice.label); option.title = String(choice.description || ''); permissionSelect.append(option); }); permissionSelect.value = String(data.current || 'full_access'); } catch (error) { permissionSelect.innerHTML = '<option value="full_access">Full permission</option>'; permissionSelect.value = 'full_access'; console.warn('permission settings unavailable', error); } }
    async function changePermission() { permissionSelect.disabled = true; try { const response = await fetch('/api/permissions', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({mode:permissionSelect.value})}); const data = await response.json(); if (!response.ok || !data.ok) throw new Error(data.error || 'Permission update failed'); permissionSelect.value = String(data.current || permissionSelect.value); status.textContent = 'Permission level applied · ' + String(data.choices?.find(choice => choice.value === data.current)?.label || data.current); } catch (error) { status.textContent = 'Permission update failed · ' + error.message; await refreshPermissions(); } finally { permissionSelect.disabled = false; } }
    connectPiAudioButton.addEventListener('click', connectPiAudio); permissionSelect.addEventListener('change', changePermission);
    resizeHud();window.addEventListener('resize',resizeHud);setVadSensitivity(0.5, false);loadVadSensitivity();setHud('IDLE');requestAnimationFrame(hudFrame);healthCheck();refreshPermissions();refreshLayers();refreshTasks();refreshAudioDevices().then(()=>{if(!recording&&!piMicActive)startRecording().catch(error=>{status.textContent='Auto-listening unavailable: '+error.message;setHud('OFFLINE');});});setInterval(()=>{refreshTasks();refreshTimingLabels();if(piMicActive)pollPiMicResult();},450);
  </script>
</body>
</html>'''

# Keep the compact inline HUD implementation above as the sole browser surface.
DUME_INDEX_HTML = DUME_INDEX_HTML.replace("JARVIS", "DU-ME 4")

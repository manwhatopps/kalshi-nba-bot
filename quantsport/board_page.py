"""The game board page: a static shell that reads board.json (published beside it).

`python -m quantsport board` refreshes the ledger from the current Kalshi listings, rebuilds data/board/board.json and
writes data/board/gameboard.html. The design tokens are the same as the fund dashboard's (bot/slip_page.py).
"""
from __future__ import annotations

from . import board

PAGE = r"""<title>QuantSport Game Board</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap">
<style>
/* layout: a scorer's sheet. One column of game cards per sport; every card puts our projected score beside Kalshi's line,
   and the matchup page reads top to bottom like a scouting report. Away side is always the neutral ink, home side the accent. */
:root{
  --bg:#edf0f4; --card:#ffffff; --ink:#16202b; --muted:#5b6878; --line:#d3dae3; --soft:#f4f6f9;
  --accent:#2447d6; --accent-ink:#ffffff; --away:#66758a; --good:#0f7a4d; --warn:#9a5b00; --bad:#b3261e; --hold:#fff4d6; --hold-ink:#4d3a00;
  --display:"Space Grotesk",system-ui,sans-serif; --body:"Inter",system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --bg:#10151c; --card:#19212b; --ink:#e8edf3; --muted:#9aa7b6; --line:#2c3846; --soft:#141b24;
  --accent:#8aa2ff; --accent-ink:#0c1220; --away:#a9b5c4; --good:#55c996; --warn:#e9b455; --bad:#ff8a80; --hold:#3a3012; --hold-ink:#ffe9a8; color-scheme:dark } }
:root[data-theme="dark"]{
  --bg:#10151c; --card:#19212b; --ink:#e8edf3; --muted:#9aa7b6; --line:#2c3846; --soft:#141b24;
  --accent:#8aa2ff; --accent-ink:#0c1220; --away:#a9b5c4; --good:#55c996; --warn:#e9b455; --bad:#ff8a80; --hold:#3a3012; --hold-ink:#ffe9a8; color-scheme:dark }
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font-family:var(--body);font-size:15px;line-height:1.45}
.wrap{max-width:1120px;margin:0 auto;padding-block:18px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:flex;flex-direction:column;gap:18px}
h1,h2,h3{font-family:var(--display);margin:0;text-wrap:balance;letter-spacing:-.01em}
h1{font-size:1.9rem} h2{font-size:1.25rem} h3{font-size:1rem}
p{margin:0} .muted{color:var(--muted)} .small{font-size:.84rem} .num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.eyebrow{font-family:var(--mono);font-size:.72rem;letter-spacing:.09em;text-transform:uppercase;color:var(--muted)}
button,select,input{font:inherit;color:inherit}
button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
header.top{display:flex;flex-wrap:wrap;align-items:center;gap:10px 18px;justify-content:space-between;border-bottom:1px solid var(--line);padding-bottom:12px}
.brand{font-family:var(--display);font-weight:700;font-size:1.05rem;letter-spacing:.02em} .brand span{color:var(--accent)}
nav.tabs{display:flex;flex-wrap:wrap;gap:4px}
nav.tabs button{background:none;border:0;padding:6px 10px;border-radius:8px;cursor:pointer;color:var(--muted);font-weight:600}
nav.tabs button[aria-current="page"]{background:var(--card);color:var(--ink);box-shadow:inset 0 0 0 1px var(--line)}
.notice{background:var(--hold);color:var(--hold-ink);border-radius:10px;padding:10px 12px;font-size:.9rem}
#app{display:flex;flex-direction:column;gap:14px;min-width:0}
.bar{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:end;justify-content:space-between}
.seg{display:inline-flex;align-self:flex-start;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card)}
.seg button{background:none;border:0;padding:7px 12px;cursor:pointer;color:var(--muted);font-weight:600}
.seg button[aria-pressed="true"]{background:var(--accent);color:var(--accent-ink)}
.filters{display:flex;flex-wrap:wrap;gap:10px}
.filters label{display:flex;flex-direction:column;gap:3px;font-size:.7rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.filters select,.filters input{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:7px 9px;font-size:.92rem;text-transform:none;letter-spacing:0;min-width:0}
.games{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.game{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;display:flex;flex-direction:column;gap:10px;min-width:0;text-align:left;cursor:pointer}
.game:hover{border-color:var(--accent)}
.when{display:flex;justify-content:space-between;gap:8px;font-family:var(--mono);font-size:.72rem;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)}
.side{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:10px;align-items:center}
.chip{font-family:var(--mono);font-weight:600;font-size:.74rem;min-width:44px;text-align:center;padding:4px 6px;border-radius:6px;border:1.5px solid var(--away);color:var(--away)}
.side.home .chip{border-color:var(--accent);color:var(--accent)}
.tname{min-width:0;overflow-wrap:anywhere;font-weight:600;line-height:1.2} .tname small{display:block;font-weight:400;color:var(--muted);font-size:.76rem}
.pts{font-family:var(--display);font-weight:700;font-size:1.7rem;font-variant-numeric:tabular-nums;line-height:1}
.lines{display:grid;grid-template-columns:auto minmax(0,1fr);gap:3px 10px;border-top:1px solid var(--line);padding-top:8px;font-size:.84rem}
.lines dt{font-family:var(--mono);font-size:.7rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);padding-top:2px} .lines dd{margin:0;min-width:0}
.tag{display:inline-block;font-family:var(--mono);font-size:.7rem;border-radius:999px;padding:1px 8px;border:1px solid var(--line);color:var(--muted)}
.tag.good{color:var(--good);border-color:var(--good)} .tag.bad{color:var(--bad);border-color:var(--bad)} .tag.diff{color:var(--warn);border-color:var(--warn)}
.empty{background:var(--card);border:1px dashed var(--line);border-radius:12px;padding:22px;color:var(--muted)}
.back{background:none;border:0;padding:0;color:var(--accent);cursor:pointer;font-weight:600;align-self:flex-start}
.hero{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;display:flex;flex-direction:column;gap:14px}
.score{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:12px;align-items:center}
.score .t{min-width:0} .score .t.h{text-align:right}
.score .t b{display:block;font-family:var(--display);font-size:2.6rem;line-height:1;font-variant-numeric:tabular-nums}
.score .t.a b{color:var(--away)} .score .t.h b{color:var(--accent)}
.score .at{font-family:var(--mono);color:var(--muted);font-size:.8rem}
.wp{height:10px;border-radius:999px;background:var(--accent);overflow:hidden;display:flex} .wp i{display:block;background:var(--away);height:100%}
.wplabels{display:flex;justify-content:space-between;font-family:var(--mono);font-size:.76rem;color:var(--muted)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;display:flex;flex-direction:column;gap:10px;min-width:0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.86rem} th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left;white-space:normal} th{color:var(--muted);font-weight:600;font-size:.7rem;letter-spacing:.05em;text-transform:uppercase}
tr:last-child td{border-bottom:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.tiles div{background:var(--card);padding:9px 11px;min-width:0} .tiles b{display:block;font-family:var(--mono);font-size:1.02rem} .tiles span{font-size:.68rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.rankbar{display:inline-block;vertical-align:middle;width:70px;height:6px;border-radius:999px;background:var(--soft);box-shadow:inset 0 0 0 1px var(--line);overflow:hidden;margin-left:6px}
.rankbar i{display:block;height:100%;background:var(--away)} .rankbar.h i{background:var(--accent)}
.duo{display:flex;height:22px;border-radius:6px;overflow:hidden;font-family:var(--mono);font-size:.72rem}
.duo span{display:flex;align-items:center;justify-content:center;min-width:0;color:var(--accent-ink);background:var(--accent)} .duo span+span{background:var(--soft);color:var(--muted);box-shadow:inset 0 0 0 1px var(--line)}
.duo.a span:first-child{background:var(--away)}
.form{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px;align-items:end;height:96px}
.form div{display:flex;flex-direction:column;justify-content:flex-end;align-items:center;gap:3px;height:100%;min-width:0}
.form i{display:block;width:60%;border-radius:3px 3px 0 0;background:var(--away);min-height:2px} .form.h i{background:var(--accent)} .form i.neg{opacity:.45}
.form small{font-family:var(--mono);font-size:.66rem;color:var(--muted);white-space:nowrap}
ol.steps{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:10px} ol.steps li{min-width:0}
table.parts{margin-top:6px} table.parts td{white-space:normal} table.parts td.num{white-space:nowrap}
td.drv{width:34%;min-width:110px} .track{position:relative;display:block;height:10px;background:var(--soft);border-radius:999px;box-shadow:inset 0 0 0 1px var(--line)}
.track::after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--muted)}
.track i{position:absolute;top:0;bottom:0;border-radius:999px;background:var(--away)} .track i.h{background:var(--accent)}
.why{border-color:var(--accent)}
details summary{cursor:pointer;font-weight:600;color:var(--accent)} details .scroll{margin-top:8px}
ul.plain{margin:0;padding-left:18px;display:flex;flex-direction:column;gap:4px;font-size:.88rem} li{overflow-wrap:anywhere}
.method{max-width:68ch;display:flex;flex-direction:column;gap:14px} .method h3{margin-bottom:2px}
footer{color:var(--muted);font-size:.8rem;border-top:1px solid var(--line);padding-top:12px}
@media (max-width:520px){ h1{font-size:1.5rem} .score .t b{font-size:2rem} .pts{font-size:1.45rem} }
</style>
<div class="wrap">
  <header class="top">
    <div class="brand">QUANT<span>SPORT</span> · GAME BOARD</div>
    <nav class="tabs" aria-label="Views">
      <button type="button" data-view="board">Game board</button>
      <button type="button" data-view="results">Results</button>
      <button type="button" data-view="method">How it works</button>
    </nav>
  </header>
  <p class="notice">Research view, not betting advice. These projections have not beaten Kalshi's own prices on any market we tested, so a gap between the two is a question to look into, not a bet.</p>
  <main id="app"><p class="empty">Loading the board…</p></main>
  <footer id="foot"></footer>
</div>
<script>
(function(){
const $=(s,r=document)=>r.querySelector(s), app=$('#app');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const f1=v=>v==null?'–':(+v).toFixed(1), pct=v=>v==null?'–':Math.round(v*100)+'%';
const sign=(v,d=2)=>v==null?'–':(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(d);
const SPORTS=[['NFL','NFL'],['NBA','NBA'],['NCAAF','College football']];
let D=null, state={sport:'NFL',show:'upcoming',q:'',ball:'away'};
try{const s=JSON.parse(localStorage.getItem('qs-board')||'{}'); if(s.sport) state.sport=s.sport; if(s.show) state.show=s.show;}catch(e){}
const save=()=>{try{localStorage.setItem('qs-board',JSON.stringify({sport:state.sport,show:state.show}))}catch(e){}};
const when=iso=>{const d=new Date(iso);return d.toLocaleString('en-US',{timeZone:'America/New_York',weekday:'short',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'})+' ET'};
const short=(g,side)=>g.sport==='NCAAF'?(side==='home'?g.home:g.away):(side==='home'?g.home:g.away);
const code=(g,side)=>{const t=side==='home'?g.home:g.away; return g.sport==='NCAAF'?t.replace(/[^A-Za-z ]/g,'').split(' ').map(w=>w[0]).join('').slice(0,4).toUpperCase()||t.slice(0,4).toUpperCase():t};
const lead=(g,m)=>m==null?'–':Math.abs(m)<0.05?'Even':(m>0?short(g,'home'):short(g,'away'))+' by '+Math.abs(m).toFixed(1);
function ours(g){return lead(g,g.mu)+' · total '+f1(g.total)+' · '+pct(g.mu>=0?g.p_home:1-g.p_home)+' to win'}
function kalshi(g){ if(g.mkt_p_home==null&&g.mkt_margin==null) return 'No Kalshi line read';
  const fav=g.mkt_p_home==null?null:(g.mkt_p_home>=.5?short(g,'home'):short(g,'away'));
  return [g.mkt_margin!=null?lead(g,g.mkt_margin):null, g.mkt_total!=null?'total '+f1(g.mkt_total):null, g.mkt_p_home!=null?fav+' '+pct(Math.max(g.mkt_p_home,1-g.mkt_p_home))+' to win':null].filter(Boolean).join(' · ')}
function gap(g){return g.mkt_margin==null?null:g.mu-g.mkt_margin}
function pickLine(g){const w=g.why; return w.pick_side+(w.pick_margin>=0.05?' by '+w.pick_margin.toFixed(1):'')+' · '+pct(w.pick_conf)+' to win'}
function whyPanel(g){ const w=g.why; if(!w) return '';
  const m=Math.max(1,...w.parts.map(x=>Math.abs(x.pts)));
  const rows=w.parts.map(x=>{const toHome=x.pts>=0, wd=Math.round(46*Math.abs(x.pts)/m);
    return '<tr><td>'+esc(x.label)+'</td><td class="num">'+sign(x.pts,1)+'</td><td class="drv"><span class="track"><i class="'+(toHome?'h':'a')+'" style="width:'+wd+'%;'+(toHome?'left:50%':'right:50%')+'"></i></span></td><td class="muted small">toward '+esc(toHome?g.home:g.away)+'</td></tr>'}).join('');
  return '<div class="panel why"><p class="eyebrow">How this pick was made</p><h2>Pick: '+esc(pickLine(g))+'</h2>'
  +'<ol class="steps"><li><b>The model says '+esc(lead(g,g.mu))+'.</b> '+esc(w.model.charAt(0).toUpperCase()+w.model.slice(1))+'. Its number is the sum of these parts, in points:'
  +'<div class="scroll"><table class="parts"><tbody>'+rows+'<tr><td><b>Model margin</b></td><td class="num"><b>'+sign(g.mu,1)+'</b></td><td></td><td class="muted small">'+esc(lead(g,g.mu))+'</td></tr></tbody></table></div></li>'
  +'<li><b>Kalshi says '+esc(g.mkt_margin==null?'nothing on the margin':lead(g,g.mkt_margin))+(g.mkt_p_home!=null?' ('+esc(g.mkt_p_home>=.5?g.home:g.away)+' '+pct(Math.max(g.mkt_p_home,1-g.mkt_p_home))+' to win)':'')+'.</b> That is real money pricing everything public, including injuries and news the model never sees.</li>'
  +'<li><b>The pick follows '+esc(w.follows)+'.</b> '+esc(w.basis)+'</li></ol>'
  +((w.notes||[]).length?'<ul class="plain">'+w.notes.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':'')+'</div>'}
function resultTag(g){ if(g.status!=='final') return g.locked?'<span class="tag">Locked · awaiting result</span>':'';
  const act=g.home_pts-g.away_pts, ok=act!==0&&((g.mu>0)===(act>0));
  return '<span class="tag '+(ok?'good':'bad')+'">'+(act===0?'Tie':ok?'Winner correct':'Winner wrong')+'</span>'}
function card(g){ const d=gap(g);
  return '<button type="button" class="game" data-open="'+esc(g.id)+'"><div class="when"><span>'+esc(g.status==='final'?'Final':when(g.start))+'</span><span>'+esc(g.sport==='NCAAF'?'CFB':g.sport)+'</span></div>'
  +['away','home'].map(s=>'<div class="side '+s+'"><span class="chip">'+esc(code(g,s))+'</span><span class="tname">'+esc(g[s+'_name'])+'<small>'+esc(g['rec_'+s]||'')+(s==='home'?' · home':'')+'</small></span><span class="pts">'+f1(g['proj_'+s])+'</span></div>').join('')
  +'<dl class="lines"><dt>Model</dt><dd>'+esc(ours(g))+'</dd><dt>Kalshi</dt><dd>'+esc(kalshi(g))+'</dd>'+(g.why?'<dt>Pick</dt><dd><b>'+esc(pickLine(g))+'</b></dd>':'')
  +(g.status==='final'?'<dt>Final</dt><dd class="num">'+esc(code(g,'away'))+' '+g.away_pts+' · '+esc(code(g,'home'))+' '+g.home_pts+'</dd>':'')+'</dl>'
  +'<div>'+resultTag(g)+(d!=null&&Math.abs(d)>=3&&g.status!=='final'?' <span class="tag diff">We differ from Kalshi by '+Math.abs(d).toFixed(1)+'</span>':'')+'</div></button>'}
function board(){ const all=D.games.filter(g=>g.sport===state.sport);
  const q=state.q.trim().toLowerCase();
  let gs=all.filter(g=>state.show==='all'||(state.show==='upcoming'?g.status!=='final':g.status==='final'));
  if(q) gs=gs.filter(g=>[g.home,g.away,g.home_name,g.away_name].join(' ').toLowerCase().includes(q));
  if(state.show==='final') gs=gs.slice().reverse();
  const n=k=>D.games.filter(g=>g.sport===k&&g.status!=='final').length;
  app.innerHTML='<div class="bar"><div><p class="eyebrow">Projected scores beside Kalshi\'s line</p><h1>Game board</h1></div>'
  +'<div class="filters"><label>Find a team<input id="q" type="search" value="'+esc(state.q)+'" placeholder="Dallas, PHI, Duke…"></label>'
  +'<label>Show<select id="show">'+[['upcoming','Upcoming'],['final','Finished'],['all','All']].map(o=>'<option value="'+o[0]+'"'+(state.show===o[0]?' selected':'')+'>'+o[1]+'</option>').join('')+'</select></label></div></div>'
  +'<div class="seg" role="group" aria-label="Sport">'+SPORTS.map(s=>'<button type="button" data-sport="'+s[0]+'" aria-pressed="'+(state.sport===s[0])+'">'+s[1]+' <span class="num">'+n(s[0])+'</span></button>').join('')+'</div>'
  +'<p class="small muted">'+gs.length+' game'+(gs.length===1?'':'s')+'. Scores are the rating model\'s projection, saved before kickoff. Open a game for the matchup.</p>'
  +(gs.length?'<div class="games">'+gs.map(card).join('')+'</div>':'<p class="empty">'+(all.length?'No games match. Try "All" or clear the search.':'No '+esc(SPORTS.find(s=>s[0]===state.sport)[1])+' games are on the board yet. A game appears once Kalshi lists it and a run has saved its projection.')+'</p>');
  $('#q').oninput=e=>{state.q=e.target.value; const p=e.target.selectionStart; board(); const i=$('#q'); i.focus(); i.setSelectionRange(p,p)};
  $('#show').onchange=e=>{state.show=e.target.value; save(); board()};
}
function rankbar(rank,n,h){return '<span class="rankbar'+(h?' h':'')+'" title="rank '+rank+' of '+n+'"><i style="width:'+Math.round(100*(n+1-rank)/n)+'%"></i></span>'}
function unitVal(k,v){return (k==='pass_epa'||k==='rush_epa')?sign(v):(v*100).toFixed(1)+'%'}
function nflPanels(g){ const P=D.profiles&&D.profiles.teams||{}, a=P[g.away], h=P[g.home]; if(!a||!h) return '';
  const lg=D.profiles.league, n=lg.teams, off=state.ball==='away'?a:h, def=state.ball==='away'?h:a, oc=state.ball==='away'?g.away:g.home, dc=state.ball==='away'?g.home:g.away, oh=state.ball==='home';
  const snap=(t,c,isH)=>'<div class="panel"><h3>'+esc(c)+' · season to date</h3><div class="tiles"><div><span>Net EPA / play</span><b>'+sign(t.net_epa)+'</b><small class="muted">#'+t.net_rank+'</small></div><div><span>Offence</span><b>'+sign(t.off_epa)+'</b><small class="muted">#'+t.off_rank+'</small></div><div><span>Defence allowed</span><b>'+sign(t.def_epa)+'</b><small class="muted">#'+t.def_rank+'</small></div><div><span>Points / drive</span><b>'+t.ppd.toFixed(2)+'</b><small class="muted">allows '+t.ppd_allowed.toFixed(2)+'</small></div></div><p class="small muted">'+t.games+' games, through week '+t.through_week+'. Rank among '+n+' teams.</p></div>';
  const rows=D.units.map(u=>'<tr><td>'+esc(u.label)+'<br><span class="muted small">'+esc(u.what)+'</span></td><td>'+unitVal(u.key,off.off[u.key].v)+'</td><td>#'+off.off[u.key].rank+rankbar(off.off[u.key].rank,n,oh)+'</td><td>'+unitVal(u.key,def.deff[u.key].v)+'</td><td>#'+def.deff[u.key].rank+rankbar(def.deff[u.key].rank,n,!oh)+'</td></tr>').join('');
  const duo=(t,c,cls)=>'<p class="small"><b>'+esc(c)+'</b> · '+(t.pass_rate*100).toFixed(1)+'% dropbacks</p><div class="duo '+cls+'"><span style="width:'+(t.pass_rate*100).toFixed(1)+'%">pass</span><span style="width:'+(100-t.pass_rate*100).toFixed(1)+'%">run</span></div>';
  const form=(t,cls)=>{const m=Math.max(.05,...[a,h].flatMap(x=>x.form.map(f=>Math.abs(f.net||0)))); return '<div class="form '+cls+'">'+t.form.map(f=>'<div><small>'+(f.net==null?'bye':sign(f.net))+'</small><i class="'+(f.net<0?'neg':'')+'" style="height:'+(f.net==null?0:Math.round(60*Math.abs(f.net)/m))+'px"></i><small>W'+f.week+(f.opp?' '+esc(f.opp):'')+'</small></div>').join('')+'</div>'};
  return '<div class="grid2">'+snap(a,g.away_name,false)+snap(h,g.home_name,true)+'</div>'
  +'<div class="panel"><div class="bar"><h2>Offence against defence</h2><div class="seg" role="group" aria-label="Which offence"><button type="button" data-ball="away" aria-pressed="'+(state.ball==='away')+'">'+esc(g.away)+' ball</button><button type="button" data-ball="home" aria-pressed="'+(state.ball==='home')+'">'+esc(g.home)+' ball</button></div></div>'
  +'<div class="scroll"><table><thead><tr><th>Unit</th><th>'+esc(oc)+' offence</th><th>Rank</th><th>'+esc(dc)+' defence allows</th><th>Rank</th></tr></thead><tbody>'+rows+'</tbody></table></div>'
  +'<p class="small muted">Longer bar = better rank; #1 is best (for a defence, allowing the least; for sacks, taking the fewest or getting the most). Plain season averages, not adjusted for opponent. They describe the matchup and do not feed the projected score.</p></div>'
  +'<div class="grid2"><div class="panel"><h2>How they play</h2>'+duo(a,g.away,'a')+duo(h,g.home,'')+'<p class="small muted">Share of dropbacks on first and second down with the score within 7 and the game in the balance. League: '+(lg.pass_rate*100).toFixed(1)+'%.</p>'
  +'<div class="tiles"><div><span>'+esc(g.away)+' seconds / snap</span><b>'+a.tempo.toFixed(1)+'</b></div><div><span>'+esc(g.home)+' seconds / snap</span><b>'+h.tempo.toFixed(1)+'</b></div><div><span>League</span><b>'+lg.tempo.toFixed(1)+'</b></div></div><p class="small muted">Time between snaps within a drive in the same close-game situations. Lower is faster.</p></div>'
  +'<div class="panel"><h2>Recent form · net EPA per play</h2><p class="small"><b>'+esc(g.away)+'</b></p>'+form(a,'')+'<p class="small"><b>'+esc(g.home)+'</b></p>'+form(h,'h')+'<p class="small muted">Offence EPA minus EPA allowed, by week. Faded bars are below zero. Both teams share one scale.</p></div></div>'}
function lastSix(g){ const t=(rows,c)=>'<div class="panel"><h3>'+esc(c)+' · last '+rows.length+'</h3>'+(rows.length?'<div class="scroll"><table><thead><tr><th>Game</th><th>Score</th><th>Margin</th></tr></thead><tbody>'+rows.map(r=>'<tr><td>'+esc(r.date)+' '+esc(r.opp)+'</td><td>'+r.pf+'–'+r.pa+'</td><td>'+sign(r.pf-r.pa,0)+'</td></tr>').join('')+'</tbody></table></div>':'<p class="muted small">No finished games this season.</p>')+'</div>';
  return '<div class="grid2">'+t(g.form_away,g.away_name)+t(g.form_home,g.home_name)+'</div>'}
function detail(g){ const s=D.sports[g.sport]||{}, d=gap(g), ph=g.p_home;
  const cmp=[['Win chance ('+esc(short(g,'home'))+')',pct(ph),pct(g.mkt_p_home),g.mkt_p_home==null?'–':sign((ph-g.mkt_p_home)*100,0)+' pts'],
             ['Margin',esc(lead(g,g.mu)),esc(lead(g,g.mkt_margin)),d==null?'–':sign(d,1)+' toward '+esc(d>0?short(g,'home'):short(g,'away'))],
             ['Total points',f1(g.total),f1(g.mkt_total),g.mkt_total==null?'–':sign(g.total-g.mkt_total,1)]];
  app.innerHTML='<button type="button" class="back" data-view="board">← All games</button>'
  +'<div class="hero"><p class="eyebrow">'+esc(SPORTS.find(x=>x[0]===g.sport)[1])+' · '+esc(when(g.start))+' · '+esc(g.status)+'</p><h1>'+esc(g.away_name)+' at '+esc(g.home_name)+'</h1>'
  +'<div class="score"><div class="t a"><span class="eyebrow">'+esc(g.away)+' · '+esc(g.rec_away||'')+'</span><b>'+f1(g.proj_away)+'</b></div><span class="at">model score</span><div class="t h"><span class="eyebrow">'+esc(g.home)+' · '+esc(g.rec_home||'')+' · home</span><b>'+f1(g.proj_home)+'</b></div></div>'
  +'<div><div class="wp" role="img" aria-label="Model win chance: '+esc(g.away)+' '+pct(1-ph)+', '+esc(g.home)+' '+pct(ph)+'"><i style="width:'+((1-ph)*100).toFixed(1)+'%"></i></div><div class="wplabels"><span>'+esc(g.away)+' '+pct(1-ph)+'</span><span>model win chance</span><span>'+esc(g.home)+' '+pct(ph)+'</span></div></div>'
  +(g.status==='final'?'<p><b class="num">Final: '+esc(g.away)+' '+g.away_pts+' · '+esc(g.home)+' '+g.home_pts+'</b> '+resultTag(g)+'</p>':'')+'</div>'
  +whyPanel(g)
  +'<div class="panel"><h2>Model against Kalshi</h2><div class="scroll"><table><thead><tr><th></th><th>Model</th><th>Kalshi\'s line</th><th>Difference</th></tr></thead><tbody>'+cmp.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'</td><td>'+r[2]+'</td><td>'+r[3]+'</td></tr>').join('')+'</tbody></table></div>'
  +'<p class="small muted">Kalshi\'s margin and total are where its ladder of prices crosses 50%. Where the two differ, Kalshi has been the closer one more often (see Results), so read a difference as something to check, such as an injury the model cannot see.</p></div>'
  +(g.sport==='NFL'?nflPanels(g):'')
  +'<div class="grid2"><div class="panel"><h2>Team ratings</h2><div class="scroll"><table><thead><tr><th>Team</th><th>Rating</th><th>Rank</th></tr></thead><tbody>'
  +[['away',g.rating_away,g.rank_away],['home',g.rating_home,g.rank_home]].map(r=>'<tr><td>'+esc(g[r[0]+'_name'])+'</td><td>'+sign(r[1],1)+' pts</td><td>'+(r[2]?'#'+r[2]+' of '+s.teams:'–')+'</td></tr>').join('')+'</tbody></table></div>'
  +'<p class="small muted">Points better than an average team, updated after every game. Home advantage '+f1(s.hfa)+' points. A typical miss on the margin is about '+f1(g.sigma)+' points, which is why a '+f1(Math.abs(g.mu))+'-point edge is only a '+pct(Math.max(ph,1-ph))+' win chance.</p></div>'
  +'<div class="panel"><h2>Game notes</h2>'+((g.notes||[]).length?'<ul class="plain">'+g.notes.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':'<p class="small muted">'+(g.sport==='NBA'?'Nobody on either team is listed out, doubtful or questionable on the injury report we read.':'No injury report is attached for this game. Quarterback, injury and weather news is not in the projection.')+'</p>')
  +((g.watch||[]).length?'<h3>Props on the watch list</h3><ul class="plain">'+g.watch.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':'')
  +'<p class="small muted">Projection first saved '+esc(when(g.first_recorded))+', last saved '+esc(when(g.recorded))+' ('+g.revisions+' save'+(g.revisions===1?'':'s')+'). '+(g.locked?'Locked at kickoff.':'It locks at kickoff.')+'</p></div></div>'
  +lastSix(g);
  window.scrollTo(0,0)}
function recRow(label,s){ if(!s||!s.games) return '<tr><td>'+label+'</td><td colspan="7" class="muted">No graded games yet</td></tr>';
  const w=s.decided?s.winners+'/'+s.decided+' ('+Math.round(100*s.winners/s.decided)+'%)':'–', mw=s.mkt_decided?s.mkt_winners+'/'+s.mkt_decided+' ('+Math.round(100*s.mkt_winners/s.mkt_decided)+'%)':'–';
  const ats=s.ats_n?s.ats_w+'/'+s.ats_n+' ('+Math.round(100*s.ats_w/s.ats_n)+'%)':'–', ou=s.ou_n?s.ou_w+'/'+s.ou_n+' ('+Math.round(100*s.ou_w/s.ou_n)+'%)':'–';
  return '<tr><td>'+label+'</td><td>'+s.games+'</td><td>'+w+'</td><td>'+mw+'</td><td>'+(s.margin_err_same!=null?s.margin_err_same.toFixed(1):s.margin_err.toFixed(1))+'</td><td>'+(s.mkt_margin_err!=null?s.mkt_margin_err.toFixed(1):'–')+'</td><td>'+ats+'</td><td>'+ou+'</td></tr>'}
function recTable(title,note,R){ return '<div class="panel"><h2>'+title+'</h2><p class="small muted">'+note+'</p><div class="scroll"><table><thead><tr><th>Sport</th><th>Games</th><th>Our winners</th><th>Kalshi favourite won</th><th>Our margin miss</th><th>Kalshi margin miss</th><th>Against Kalshi\'s spread</th><th>Against Kalshi\'s total</th></tr></thead><tbody>'
  +SPORTS.map(s=>recRow(s[1],R&&R[s[0]])).join('')+'</tbody></table></div></div>'}
function replayPanel(P){ if(!P||!P.summary) return ''; const fr=(a,b)=>b?a+'/'+b+' ('+Math.round(100*a/b)+'%)':'–';
  const row=(label,s)=>(!s||!s.games)?'':'<tr><td>'+label+'</td><td>'+s.games+'</td><td>'+fr(s.pick_w,s.pick_n)+'</td><td>'+Math.round(100*s.avg_conf)+'%</td><td>'+fr(s.model_w,s.pick_n)+'</td><td>'+(s.model_miss_same!=null?s.model_miss_same.toFixed(1):'–')+'</td><td>'+(s.kalshi_miss!=null?s.kalshi_miss.toFixed(1):'–')+'</td><td>'+(s.gap15_n?fr(s.gap15_model,s.gap15_n):'–')+'</td><td>'+(s.bets?sign(s.roi*100,1)+'% ± '+(s.roi_se*100).toFixed(0):'–')+'</td></tr>';
  const nfl=(P.games||[]).filter(g=>g.sport==='NFL');
  return '<div class="panel"><h2>Replay: '+esc(P.start)+' to '+esc(P.end)+'</h2><p class="small muted">Every finished game in that stretch run back through the pick logic. The model sees only earlier games; Kalshi\'s line is the one our own scan saw before kickoff; the pick follows Kalshi.</p>'
  +'<div class="scroll"><table><thead><tr><th>Sport</th><th>Games</th><th>Picks won</th><th>Prices implied</th><th>Model alone</th><th>Model margin miss</th><th>Kalshi margin miss</th><th>Model\'s side when 1.5+ apart</th><th>Betting every pick</th></tr></thead><tbody>'
  +row('NFL',P.summary.NFL)+row('NBA',P.summary.NBA)+row('College football',P.summary.NCAAF)+row('<b>All</b>',P.summary.ALL)+'</tbody></table></div>'
  +'<p class="small muted">"Betting every pick" is the return per $1 from buying the picked side at the price we saw, after Kalshi\'s fee. Following the market earns about minus the fee on average; one weekend swings widely around that.</p>'
  +(nfl.length?'<details><summary>NFL game by game</summary><div class="scroll"><table><thead><tr><th>Game</th><th>Model</th><th>Kalshi</th><th>Final</th><th>Pick</th><th>Biggest reason in the model</th></tr></thead><tbody>'
    +nfl.map(g=>{const ld=m=>m==null?'–':(Math.abs(m)<0.05?'Even':(m>0?g.home:g.away)+' by '+Math.abs(m).toFixed(1));
      return '<tr><td>'+esc(g.away)+' at '+esc(g.home)+'</td><td>'+esc(ld(g.model_mu))+'</td><td>'+esc(ld(g.kalshi_mu))+'</td><td>'+esc(g.away)+' '+g.away_pts+', '+esc(g.home)+' '+g.home_pts+'</td><td><span class="tag '+(g.pick_won?'good':'bad')+'">'+esc(g.pick)+' '+(g.pick_won?'won':'lost')+'</span></td><td style="white-space:normal">'+(g.top?esc(g.top.label)+' ('+sign(g.top.pts,1)+')':'')+'</td></tr>'}).join('')+'</tbody></table></div></details>':'')+'</div>'}
function nflModel(M){ if(!M||!M.table) return ''; const a=M.add_to_line||{}, p=v=>v==null?'–':(v*100).toFixed(1)+'%';
  return '<div class="panel"><h2>NFL play-by-play model against the betting line</h2><p class="small muted">Every game since 2023 projected from play-by-play before it, compared with the closing betting line and with the simpler points-rating model.</p>'
  +'<div class="scroll"><table><thead><tr><th>Season</th><th>Games</th><th>Model winners</th><th>Points model</th><th>Line favourite</th><th>Model margin miss</th><th>Points model</th><th>Line</th><th>Model vs the line</th></tr></thead><tbody>'
  +M.table.map(r=>'<tr><td>'+esc(r.season==='all'?'All':r.season)+'</td><td>'+r.games+'</td><td>'+p(r.eff_winners)+'</td><td>'+p(r.elo_winners)+'</td><td>'+p(r.line_winners)+'</td><td>'+r.eff_miss.toFixed(2)+'</td><td>'+r.elo_miss.toFixed(2)+'</td><td>'+r.line_miss.toFixed(2)+'</td><td>'+p(r.ats)+' of '+r.ats_n+'</td></tr>').join('')+'</tbody></table></div>'
  +'<p class="small">Once the line is known, the model\'s extra weight on the margin is <b class="num">'+sign(a.coef,2)+'</b> (z '+sign(a.z,1)+', '+a.n+' games). It would need to be clearly above zero for a pick to move off the line.</p>'
  +((M.gaps||[]).length?'<p class="small muted">When the model and the line disagreed: '+M.gaps.filter(x=>x.n).map(x=>(x.hi<90?x.lo+'–'+x.hi:x.lo+'+')+' points apart, the result fell on the model\'s side '+x.model_side+' of '+x.n+' times ('+Math.round(100*x.share)+'%)').join('; ')+'.</p>':'')+'</div>'}
function nbaModel(M){ if(!M||!M.table) return ''; const a=M.add_to_line||{}, p=v=>v==null?'–':(v*100).toFixed(1)+'%', f=v=>v==null?'–':v.toFixed(2);
  return '<div class="panel"><h2>NBA model against Kalshi\'s line</h2><p class="small muted">Team efficiency, the players available and results so far, each game projected only from earlier games. Kalshi\'s line exists for games since January 2026.</p>'
  +'<div class="scroll"><table><thead><tr><th>Season</th><th>Games</th><th>Model winners</th><th>Points model</th><th>Model margin miss</th><th>Points model</th><th>Games with a Kalshi line</th><th>Model miss there</th><th>Kalshi miss</th><th>Model vs Kalshi</th></tr></thead><tbody>'
  +M.table.map(r=>'<tr><td>'+esc(r.season==='all'?'All':r.season)+'</td><td>'+r.games+'</td><td>'+p(r.eff_winners)+'</td><td>'+p(r.elo_winners)+'</td><td>'+f(r.eff_miss)+'</td><td>'+f(r.elo_miss)+'</td><td>'+(r.line_games||0)+'</td><td>'+f(r.eff_miss_line_games)+'</td><td>'+f(r.line_miss)+'</td><td>'+(r.ats_n?p(r.ats)+' of '+r.ats_n:'–')+'</td></tr>').join('')+'</tbody></table></div>'
  +'<p class="small">Once Kalshi\'s line is known, the model\'s extra weight on the margin is <b class="num">'+sign(a.coef,2)+'</b> (z '+sign(a.z,1)+', '+a.n+' games).</p></div>'}
function results(){ const R=D.record||{}, wk=R.nfl_weeks||[];
  app.innerHTML='<div><p class="eyebrow">The record</p><h1>Results</h1></div>'
  +recTable('Saved before kickoff','Only projections saved before the game started count here. Saving began '+(R.first_pick?esc(when(R.first_pick)):'today')+', so this table fills in as games finish.',R.live)
  +recTable('This season, backtest','The same model run back over this season, each game projected from ratings as they stood before it. Not saved publicly at the time, so it is a test of the method, not a record. Kalshi\'s line is its last pre-game price.',R.backtest)
  +replayPanel(R.replay)
  +nflModel(R.nfl_model)
  +nbaModel(R.nba_model)
  +'<div class="panel"><h3>How to read it</h3><ul class="plain"><li><b>Margin miss</b> is the average number of points the projected margin was off by. Lower is better; compare the two columns.</li><li><b>Against Kalshi\'s spread / total</b> counts only games where we differed from Kalshi by a point or more, and asks which side of Kalshi\'s number the result fell on. 50% is a coin flip; a bettor needs about 52% just to cover fees.</li><li>Nothing here has shown the model beats Kalshi. That is why the fund stays in cash unless a tested rule says otherwise.</li></ul></div>'
  +(wk.length?'<div class="panel"><h2>NFL by week, backtest</h2><div class="scroll"><table><thead><tr><th>Week of</th><th>Games</th><th>Our winners</th><th>Kalshi favourite won</th><th>Our margin miss</th><th>Kalshi margin miss</th></tr></thead><tbody>'
    +wk.map(s=>'<tr><td>'+esc(String(s.week).split('/')[0])+'</td><td>'+s.games+'</td><td>'+(s.decided?s.winners+'/'+s.decided:'–')+'</td><td>'+(s.mkt_decided?s.mkt_winners+'/'+s.mkt_decided:'–')+'</td><td>'+(s.margin_err_same!=null?s.margin_err_same.toFixed(1):s.margin_err.toFixed(1))+'</td><td>'+(s.mkt_margin_err!=null?s.mkt_margin_err.toFixed(1):'–')+'</td></tr>').join('')+'</tbody></table></div></div>':'')}
function method(){ app.innerHTML='<div><p class="eyebrow">The approach</p><h1>How it works</h1></div><div class="method">'
  +'<div><h3>How a pick is made</h3><p>Three steps, the same for every game. First the model produces a margin and shows the parts it is built from. Second, Kalshi\'s line for the same game is read. Third, the pick follows Kalshi\'s line unless the model has earned the right to move it: a model only gets weight if, on games it had not seen, it added something once the line was known. No model here has done that yet, so today every pick sits on Kalshi\'s line and the model\'s job is to explain the game and to flag where it disagrees.</p></div>'
  +'<div><h3>The NFL model</h3><p>Built from play-by-play. For passing and for rushing, every offence and defence gets a rating in expected points per play, adjusted for the opponents it faced, with recent games counting more. Each quarterback has his own rating, so a change of starter moves the passing number. An offence\'s expected efficiency in a matchup is its pass share times (its passing plus the opponent\'s pass defence) plus its run share times the rushing pair. The difference between the two teams, plus home field and rest, becomes points. Every coefficient is fitted only on earlier games.</p></div>'
  +'<div><h3>The NBA model</h3><p>Three things, combined. Team efficiency: points per 100 possessions on offence and defence, adjusted for opponents. The players available tonight: every player has a box-score value per minute, and a team\'s strength is the sum over the players in uniform of value times their usual minutes, so an injury report changes the number. Results so far: the points rating below. The weights on the three are fitted only on earlier games.</p></div>'
  +'<div><h3>College football, and the results rating</h3><p>Every team has a rating in points: how much better than average it is. After each game both ratings move a fraction of the miss. A game\'s projected margin is the rating difference plus home advantage; the total comes from the league average and each team\'s scoring tendency. The two give the projected score. The model covers the NFL, NBA and college football and knows results only.</p></div>'
  +'<div><h3>Kalshi\'s line</h3><p>Kalshi lists a ladder of markets for each game: who wins, wins by more than 3.5, over 44.5 points, and so on. The price of each is the market\'s chance. Where the ladder crosses 50% is Kalshi\'s margin and total. It is shown beside every projection because it has been the better forecast.</p></div>'
  +'<div><h3>What is not in the score</h3><p>Injuries, quarterback changes, rest, travel and weather are not in the projection. The NFL unit rankings, pass rates, tempo and recent form on a matchup page are plain season statistics from play-by-play data. They describe the game and do not change the projected score.</p></div>'
  +'<div><h3>A record you can check</h3><p>Each run saves the projection for every game that has not started. The last save before kickoff is the one that counts, and it cannot be changed afterwards. The backtest on the Results page is labelled separately because it was not saved at the time.</p></div>'
  +'<div><h3>Why this is not a list of bets</h3><p>Across every market type tested this season the rating model did not improve on Kalshi\'s price. The fund behind this board only bets when a rule has held up on games it was not built on, and most days that means no bet.</p></div>'
  +'<p class="small muted">Sources: Kalshi public market data; nflverse schedules and play-by-play; sportsdataverse college football schedules; NBA game logs; ESPN injury report.</p></div>'}
function route(){ const h=(location.hash||'#board').slice(1);
  document.querySelectorAll('nav.tabs button').forEach(b=>b.removeAttribute('aria-current'));
  const tab=h.startsWith('g-')?'board':h; const tb=$('nav.tabs button[data-view="'+tab+'"]'); if(tb) tb.setAttribute('aria-current','page');
  if(!D) return;
  if(h.startsWith('g-')){ const g=D.games.find(x=>'g-'+x.id===h); if(g){ if(g.sport!==state.sport) state.sport=g.sport; return detail(g)} }
  if(h==='results') return results(); if(h==='method') return method(); board()}
document.addEventListener('click',e=>{ const b=e.target.closest('[data-view],[data-open],[data-sport],[data-ball]'); if(!b) return;
  if(b.dataset.view){ location.hash=b.dataset.view; if(location.hash==='#'+b.dataset.view) route(); }
  else if(b.dataset.open){ location.hash='g-'+b.dataset.open }
  else if(b.dataset.sport){ state.sport=b.dataset.sport; save(); board() }
  else if(b.dataset.ball){ state.ball=b.dataset.ball; route() }});
window.addEventListener('hashchange',route);
function start(d){ D=d; $('#foot').textContent='Data as of '+when(d.made)+'. Model '+(d.model_version||'')+'. Paper research only: no order is placed from this page.'; route() }
if(window.BOARD) start(window.BOARD); else fetch('board.json').then(r=>{if(!r.ok) throw new Error(r.status); return r.json()}).then(start).catch(err=>{app.innerHTML='<p class="empty">The board data could not be loaded ('+esc(err.message)+'). Reload the page; if it still fails, the data file was not published with the page.</p>'});
})();
</script>
"""


def write() -> str:
    board.OUT.mkdir(parents=True, exist_ok=True)
    f = board.OUT / "gameboard.html"
    f.write_text(PAGE)
    return str(f)


def refresh(k=None, hours: float = 200) -> dict:
    """Scan Kalshi (listings are cached), save every upcoming game's projection, rebuild the data and the page."""
    from bot.kalshi import data_client

    from . import config, estimate, scanner, store
    from .models import stack
    cfg, con = config.load(), store.connect()
    raw = scanner.scan(k or data_client(), tuple(cfg["sports"]), hours=hours)
    n = 0
    if not raw.empty:
        game_level = raw[raw.kind.isin(["winner", "spread", "total"])]
        e = estimate.model_probs(game_level, stack.live(tuple(cfg["sports"])))
        n = board.snapshot(e, con)
    d = board.build(con)
    return dict(saved=n, games=len(d["games"]), page=write(), data=str(board.OUT / "board.json"))

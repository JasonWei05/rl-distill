const CURVES=%%CURVES%%;
const CURVESF=%%CURVESF%%;
const DONE=new Set(%%DONE%%);
const SWEEPCFG=%%SWEEPCFG%%;
const OPDCFG=%%OPDCFG%%;
const ABLCFG=%%ABLCFG%%;
const SCATTER=%%SCATTER%%;
(function(){
const W=280,H=180,M={l:38,r:10,t:22,b:26},LX0=16,LX1=20;
const tip=document.getElementById("tip");
function niceMax(v){const s=[.05,.1,.2,.25,.3,.4,.5,.6,.7,.8,.9,1];return s.find(x=>x>=v*1.04)||1}
function niceStep(max){const raw=max/4,p=Math.pow(10,Math.floor(Math.log10(raw))),n=raw/p;return (n<=1?1:n<=2?2:n<=2.5?2.5:n<=5?5:10)*p}
function fmtN(v){return v>=1e6?(v/1e6).toFixed(v%1e6?1:0)+"M":v>=1e3?Math.round(v/1e3)+"k":String(Math.round(v))}
function make(rootId,cfg){
  const root=document.getElementById(rootId);if(!root)return;let mode="step";
  function draw(){
    root.innerHTML="";const LG=mode==="flops";
    for(const row of cfg.rows){
      const lab=document.createElement("div");lab.className="rowlab";
      lab.innerHTML=`<span>${row.label}</span>`+row.legend.map((l,i)=>`<span class="lg"><i class="sw s${typeof l==="string"?i:l.slot}"></i>${typeof l==="string"?l:l.label}</span>`).join("");
      root.appendChild(lab);
      for(const pn of row.panels){
        const series=pn.series.map(s=>{
          const pts=LG?(CURVESF[s.id]||[]).map(([st,f,v])=>({s:st,v,x:f})):(CURVES[s.id]||[]).map(([st,v])=>({s:st,v,x:mode==="step"?st:st*s.rb}));
          return {...s,pts,best:pts.reduce((a,p)=>p.v>a.v?p:a,{v:-1}),done:DONE.has(s.id)}});
        const xmax=LG?0:Math.max(...series.flatMap(s=>s.pts.map(p=>p.x)),mode==="step"?Math.min(cfg.xmax_step,50):1);
        const refs=pn.refs||[];const NL=row.ykind==="nll";
        const ymax=NL?1:niceMax(Math.max(.05,...refs.map(r=>r.y),...series.flatMap(s=>s.pts.map(p=>p.v))));
        const nv=series.flatMap(s=>s.pts.map(p=>p.v)).filter(v=>v>0),YL0=NL?Math.floor(Math.log10(Math.min(.03,...nv))*2)/2:0,YL1=NL?Math.ceil(Math.log10(Math.max(.3,...nv))*2)/2:0;
        const xs=v=>LG?M.l+(Math.log10(Math.max(v,10**LX0))-LX0)/(LX1-LX0)*(W-M.l-M.r):M.l+v/xmax*(W-M.l-M.r),
              ys=NL?(v=>H-M.b-(Math.log10(Math.max(v,10**YL0))-YL0)/(YL1-YL0)*(H-M.t-M.b)):(v=>H-M.b-v/ymax*(H-M.t-M.b));
        const fv=v=>NL?v.toFixed(3):(v*100).toFixed(1)+"%";
        let g=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${row.label} ${pn.title} ${NL?"sampled-token NLL":"validation accuracy"}"><text x="${M.l}" y="13" class="pt">${pn.title}</text>`;
        const ystep=niceStep(ymax);
        if(NL){[.01,.02,.03,.05,.1,.2,.3,.5,1,2].filter(y=>Math.log10(y)>=YL0-1e-9&&Math.log10(y)<=YL1+1e-9).forEach(y=>{g+=`<line x1="${M.l}" x2="${W-M.r}" y1="${ys(y)}" y2="${ys(y)}" class="grid"/><text x="${M.l-5}" y="${ys(y)+3.5}" class="ax" text-anchor="end">${y}</text>`})}
        else for(let y=0;y<=ymax+1e-9;y+=ystep){g+=`<line x1="${M.l}" x2="${W-M.r}" y1="${ys(y)}" y2="${ys(y)}" class="${y===0?'base':'grid'}"/><text x="${M.l-5}" y="${ys(y)+3.5}" class="ax" text-anchor="end">${Math.round(y*100)}</text>`}
        if(LG){for(let e=LX0;e<=LX1;e++){g+=`<line x1="${xs(10**e)}" x2="${xs(10**e)}" y1="${M.t}" y2="${H-M.b}" class="grid"/><text x="${xs(10**e)}" y="${H-M.b+15}" class="ax" text-anchor="middle">${["0.01","0.1","1","10","100"][e-LX0]}</text>`}}
        else{const xstep=niceStep(xmax);for(let x=0;x<=xmax+1e-9;x+=xstep){g+=`<text x="${xs(x)}" y="${H-M.b+15}" class="ax" text-anchor="middle">${mode==="step"?Math.round(x):fmtN(x)}</text>`}}
        {let lastY=-1e9;refs.forEach(r=>{const y=ys(r.y);let ty=y-3;if(Math.abs(ty-lastY)<9)ty=lastY+9;lastY=ty;
          g+=`<line x1="${M.l}" x2="${W-M.r}" y1="${y}" y2="${y}" class="ref"/><text x="${W-M.r-2}" y="${ty}" class="reft" text-anchor="end">RL ${r.label}: ${(r.y*100).toFixed(1)}</text>`})}
        if(!series.some(s=>s.pts.length)){g+=`<text x="${(M.l+W-M.r)/2}" y="${(M.t+H-M.b)/2}" class="ax" text-anchor="middle">${series.length?"no validations yet":"no run (teacher not finished)"}</text>`}
        for(const s of series){if(!s.pts.length)continue;
          g+=`<polyline class="ln s${s.slot}" points="${s.pts.map(p=>xs(p.x).toFixed(1)+","+ys(p.v).toFixed(1)).join(" ")}"/>`;
          const bx=xs(s.best.x),by=ys(s.best.v),e=s.pts[s.pts.length-1];
          g+=`${NL?"":`<path class="bestd s${s.slot}" d="M${bx} ${by-5}L${bx+4} ${by}L${bx} ${by+5}L${bx-4} ${by}Z"/>`}<circle class="endc s${s.slot} ${s.done?"fill":"open"}" cx="${xs(e.x)}" cy="${ys(e.v)}" r="4"/>`}
        g+=`<line class="xh" y1="${M.t}" y2="${H-M.b}" x1="0" x2="0" visibility="hidden"/><rect class="hit" x="${M.l}" y="${M.t}" width="${W-M.l-M.r}" height="${H-M.t-M.b}"/></svg>`;
        const fig=document.createElement("figure");fig.className="panel";fig.innerHTML=g;root.appendChild(fig);
        const svg=fig.querySelector("svg"),xh=svg.querySelector(".xh"),hit=svg.querySelector(".hit");
        hit.addEventListener("pointermove",ev=>{const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)/r.width*W;
          const fr=Math.max(0,Math.min(1,(px-M.l)/(W-M.l-M.r)));const xv=LG?10**(LX0+fr*(LX1-LX0)):fr*xmax;
          xh.setAttribute("x1",xs(xv));xh.setAttribute("x2",xs(xv));xh.setAttribute("visibility","visible");
          const dist=q=>LG?Math.abs(Math.log10(q.x)-Math.log10(xv)):Math.abs(q.x-xv);
          const rows=series.map(s=>{if(!s.pts.length)return "";const p=s.pts.reduce((a,q)=>dist(q)<dist(a)?q:a);
            return `<div><i class="sw s${s.slot}"></i>${s.label} ${s.done?"(done)":"(running)"} <b>${fv(p.v)}</b> <span>@ step ${p.s}${LG?" · "+(p.x/1e18).toPrecision(2)+" EF":""}</span></div>`}).join("");
          tip.innerHTML=`<div class="th">${row.label} · ${pn.title} · ${mode==="step"?"step ~"+Math.round(xv):LG?"~"+(xv/1e18).toPrecision(2)+" EFLOP":"~"+fmtN(xv)+" responses"}</div>${rows}${refs.length?`<div><span>student direct RL, ×32 eval mean@32: ${refs.map(r=>`${r.label} ${(r.y*100).toFixed(1)}%`).join(", ")}</span></div>`:""}`;
          tip.hidden=false;const vr=tip.parentElement.getBoundingClientRect();
          let L=ev.clientX-vr.left+14;if(L+240>vr.width)L=ev.clientX-vr.left-254;tip.style.left=Math.max(0,L)+"px";tip.style.top=(ev.clientY-vr.top+12)+"px"});
        hit.addEventListener("pointerleave",()=>{xh.setAttribute("visibility","hidden");tip.hidden=true});
      }
    }
  }
  const ctl=document.querySelector(`[data-for="${rootId}"]`);
  if(ctl){ctl.querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>{mode=b.dataset.mode;
    ctl.querySelectorAll("button").forEach(x=>{x.classList.toggle("on",x===b);x.setAttribute("aria-pressed",x===b)});draw()}))}
  draw();
}
function scatter(rootId,cfg){
  const root=document.getElementById(rootId);if(!root)return;root.innerHTML="";
  const shape=(k,x,y,r)=>k===0?`<circle cx="${x}" cy="${y}" r="${r}"/>`:k===1?`<rect x="${x-r+.5}" y="${y-r+.5}" width="${2*r-1}" height="${2*r-1}" rx="1"/>`:`<path d="M${x} ${y-r-1}L${x+r+1} ${y+r}L${x-r-1} ${y+r}Z"/>`;
  for(const row of cfg.rows){
    const lab=document.createElement("div");lab.className="rowlab";
    lab.innerHTML=`<span>${row.label}</span>`+row.kinds.map(k=>`<span class="lg"><svg width="14" height="14" viewBox="0 0 14 14" class="mk s${k}" aria-hidden="true">${shape(k,7,7,4.5)}</svg>${cfg.kindLabels[k]}</span>`).join("");
    root.appendChild(lab);
    for(const pn of row.panels){
      // y range fitted to the points (no forced 0): pad the span, snap to a nice tick step
      const yv=pn.pts.map(p=>p.y),lo0=yv.length?Math.min(...yv):0,hi0=yv.length?Math.max(...yv):.1;
      const pad=Math.max(.01,(hi0-lo0)*.25),ystep=niceStep(Math.max(.02,hi0-lo0+2*pad));
      const ymin=Math.max(0,Math.floor((lo0-pad)/ystep)*ystep),ymax=Math.min(1,Math.ceil((hi0+pad)/ystep)*ystep);
      const xs=v=>M.l+(Math.log10(Math.max(v,10**LX0))-LX0)/(LX1-LX0)*(W-M.l-M.r), ys=v=>H-M.b-(v-ymin)/(ymax-ymin)*(H-M.t-M.b);
      let g=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${row.label} ${pn.title} best score versus compute"><text x="${M.l}" y="13" class="pt">${pn.title}</text>`;
      if(pn.pending)g+=`<text x="${W-M.r}" y="13" class="ax" text-anchor="end">${pn.pending} ${cfg.pendingLabel||"still running"}</text>`;
      for(let y=ymin;y<=ymax+1e-9;y+=ystep){const dec=ystep<.01?1:0;g+=`<line x1="${M.l}" x2="${W-M.r}" y1="${ys(y)}" y2="${ys(y)}" class="grid"/><text x="${M.l-5}" y="${ys(y)+3.5}" class="ax" text-anchor="end">${(y*100).toFixed(dec)}</text>`}
      for(let e=LX0;e<=LX1;e++){g+=`<line x1="${xs(10**e)}" x2="${xs(10**e)}" y1="${M.t}" y2="${H-M.b}" class="grid"/><text x="${xs(10**e)}" y="${H-M.b+15}" class="ax" text-anchor="middle">${["0.01","0.1","1","10","100"][e-LX0]}</text>`}
      if(!pn.pts.length)g+=`<text x="${(M.l+W-M.r)/2}" y="${(M.t+H-M.b)/2}" class="ax" text-anchor="middle">no finished runs yet</text>`;
      pn.pts.forEach((p,i)=>{g+=`<g class="mk s${p.k}${p.eval?"":" pend"}" data-i="${i}">${shape(p.k,xs(p.x),ys(p.y),4.5)}</g>`});
      g+=`</svg>`;
      const fig=document.createElement("figure");fig.className="panel";fig.innerHTML=g;root.appendChild(fig);
      const svg=fig.querySelector("svg");
      svg.addEventListener("pointermove",ev=>{const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)/r.width*W,py=(ev.clientY-r.top)/r.height*H;
        let best=null,bd=1e9;pn.pts.forEach(p=>{const d=Math.hypot(xs(p.x)-px,ys(p.y)-py);if(d<bd){bd=d;best=p}});
        if(!best||bd>14){tip.hidden=true;return}
        tip.innerHTML=`<div class="th">${row.label} · ${pn.title}</div><div><i class="sw s${best.k}"></i>${best.label} <b>${(best.y*100).toFixed(2)}%</b> ${best.best32!=null?`(split-sample ×32 over ${best.n} near-best ckpts)`:best.eval?`(×32 eval · pass@32 ${(best.p32*100).toFixed(1)}%)`:"(×32 eval pending; training-validation best)"}</div><div><span>${best.best32!=null?`best-val ckpt ×32 ${(best.best32*100).toFixed(2)}% · `:""}training-validation best ${(best.val*100).toFixed(2)}%</span></div><div><span>${(best.x/1e18).toPrecision(3)} EFLOP · ${best.detail}</span></div>`;
        tip.hidden=false;const vr=tip.parentElement.getBoundingClientRect();
        let L=ev.clientX-vr.left+14;if(L+260>vr.width)L=ev.clientX-vr.left-274;tip.style.left=Math.max(0,L)+"px";tip.style.top=(ev.clientY-vr.top+12)+"px"});
      svg.addEventListener("pointerleave",()=>{tip.hidden=true});
    }
  }
}
scatter("scatter-panels",SCATTER);
make("sweep-panels",SWEEPCFG);
make("opd-panels",OPDCFG);
make("abl-panels",ABLCFG);
})();

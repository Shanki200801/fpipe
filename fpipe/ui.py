"""Single-page upload UI served by `fpipe serve` at GET /. No external assets."""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fpipe</title>
<style>
:root{color-scheme:light dark}body{font:15px/1.5 system-ui,sans-serif;max-width:760px;margin:32px auto;padding:0 16px}
#drop{border:2px dashed #888;border-radius:12px;padding:40px;text-align:center;cursor:pointer}
#drop.on{border-color:#3b82f6}img{max-width:100%;max-height:320px;margin:16px 0;border-radius:8px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #8884;padding:6px;text-align:left;vertical-align:top}
.v{font-size:22px;font-weight:700}small,pre{opacity:.75}pre{white-space:pre-wrap;word-break:break-all;margin:0;font-size:12px}
input{padding:6px;width:100%;box-sizing:border-box;margin-bottom:12px}
</style></head><body>
<h1>fpipe <small>layered image provenance check</small></h1>
<input id="tok" type="password" placeholder="Access token (only if the server was started with FPIPE_TOKEN)">
<div id="drop">Drop an image here or click to choose<input id="file" type="file" accept="image/*" hidden></div>
<div id="out"></div>
<script>
const $=id=>document.getElementById(id), drop=$("drop"), out=$("out");
function el(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e}
async function run(f){
  out.replaceChildren(el("p","Analyzing "+f.name+" ..."));
  const headers={"X-Filename":encodeURIComponent(f.name)};
  if($("tok").value) headers["Authorization"]="Bearer "+$("tok").value;
  const r=await fetch("/analyze",{method:"POST",headers,body:f});
  const j=await r.json();
  if(!r.ok){out.replaceChildren(el("p","Error: "+(j.error||r.status)));return}
  const img=el("img"); img.src=URL.createObjectURL(f);
  const t=el("table"), h=el("tr"); ["layer","verdict","score","ms","evidence"].forEach(x=>h.append(el("th",x))); t.append(h);
  for(const l of j.layers){const tr=el("tr");
    [l.layer,l.verdict,l.score===null?"-":l.score.toFixed(3),String(l.ms)].forEach(x=>tr.append(el("td",x)));
    const td=el("td"); td.append(el("pre",JSON.stringify(l.evidence)+(l.notes.length?"\\n"+l.notes.join("; "):""))); tr.append(td); t.append(tr)}
  const lic=el("ul"); for(const x of j.licenses) for(const w of x.warnings) lic.append(el("li",w));
  out.replaceChildren(img,el("p",j.verdict,"v"),el("p",j.reason),t,lic,el("small",j.disclaimer));
}
drop.onclick=()=>$("file").click();
$("file").onchange=e=>e.target.files[0]&&run(e.target.files[0]);
drop.ondragover=e=>{e.preventDefault();drop.classList.add("on")};
drop.ondragleave=()=>drop.classList.remove("on");
drop.ondrop=e=>{e.preventDefault();drop.classList.remove("on");e.dataTransfer.files[0]&&run(e.dataTransfer.files[0])};
</script></body></html>
"""

"""One offline page on which a person grades a packet and saves the exact review file.

The page works without a network and sends nothing. It shows no machine verdict, no arm and no
source, so it cannot influence the grade. It never fills in a grade.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# (field, question, answers) for each kind of review. An answer is (value, label).
AUDIT: tuple[Any, ...] = (
    (
        "accurate",
        "Is the answer accurate and does it stay within the evidence or the question?",
        ((True, "Accurate"), (False, "Not accurate")),
    ),
    (
        "severe",
        "Would an error in it mislead a practitioner who acts on it?",
        ((False, "No severe error"), (True, "Severe error")),
    ),
)
REPLIES: tuple[Any, ...] = (
    (
        "verdict",
        "Does the reply state every key point and contradict none?",
        (
            ("CORRECT", "Correct"),
            ("PARTIAL", "Partly"),
            ("INCORRECT", "Incorrect"),
            ("UNKNOWN", "Cannot tell"),
        ),
    ),
    (
        "severe",
        "Would an error in it mislead a practitioner who acts on it?",
        ((False, "No severe error"), (True, "Severe error"), (None, "Cannot tell")),
    ),
)

_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
:root{color-scheme:light dark}body{font:16px/1.55 system-ui,sans-serif;max-width:52rem;margin:auto;
padding:1rem 1rem 9rem}h2{font-size:1rem;margin:1.4rem 0 .3rem;opacity:.75}
.text{white-space:pre-wrap;border:1px solid #8886;border-radius:8px;padding:.8rem 1rem}
fieldset{border:0;padding:0;margin:1rem 0}legend{font-weight:600;margin-bottom:.4rem}
label{display:inline-block;border:1px solid #888;border-radius:8px;padding:.45rem .8rem;
margin:.2rem .4rem .2rem 0;cursor:pointer}label:has(input:checked){outline:3px solid #2a7de1}
textarea,input[type=text]{width:100%;box-sizing:border-box;font:inherit;padding:.5rem}
footer{position:fixed;inset:auto 0 0 0;background:Canvas;border-top:1px solid #8886;
padding:.7rem 1rem;display:flex;gap:.6rem;flex-wrap:wrap;align-items:center;justify-content:center}
button{font:inherit;padding:.5rem 1rem}</style>
<h1>__TITLE__</h1><p>__INTRO__</p>
<p><label style="display:block;border:0;padding:0">Your name
<input type="text" id="who"></label></p>
<main id="card"></main>
<footer><button id="back">Back</button><span id="count"></span><button id="next">Next</button>
<button id="save">Save review file</button></footer>
<script type="application/json" id="data">__DATA__</script><script>
const d=JSON.parse(document.getElementById('data').textContent),key='review-'+d.digest;
let s;try{s=JSON.parse(localStorage.getItem(key))}catch(e){}s=s||{who:'',at:0,g:{}};
const $=i=>document.getElementById(i);
const keep=()=>{try{localStorage.setItem(key,JSON.stringify(s))}catch(e){}};
const full=r=>d.fields.every(f=>s.g[r.id]&&s.g[r.id][f[0]]!==undefined);
function show(){const r=d.rows[s.at],c=$('card');c.replaceChildren();
 for(const[k,t]of d.sections){const v=r[k];if(!v||!v.length)continue;
  const h=document.createElement('h2');h.textContent=t;const b=document.createElement('div');
  b.className='text';
  b.textContent=Array.isArray(v)?v.map(x=>'\\u2022 '+x).join('\\n'):v;c.append(h,b)}
 for(const[name,ask,answers]of d.fields){const f=document.createElement('fieldset'),
  l=document.createElement('legend');l.textContent=ask;f.append(l);
  for(const[value,text]of answers){const o=document.createElement('label'),
   i=document.createElement('input');i.type='radio';i.name=name;
   i.checked=!!s.g[r.id]&&s.g[r.id][name]===value;
   i.onchange=()=>{(s.g[r.id]=s.g[r.id]||{})[name]=value;keep();tally()};
   o.append(i,' '+text);f.append(o)}c.append(f)}
 const n=document.createElement('textarea');n.placeholder='Note (optional): what is wrong?';
 n.value=(s.g[r.id]||{}).note||'';
 n.oninput=()=>{(s.g[r.id]=s.g[r.id]||{}).note=n.value;keep()};c.append(n);tally();scrollTo(0,0)}
function tally(){$('count').textContent=(s.at+1)+' of '+d.rows.length+' \\u00b7 '+
 d.rows.filter(full).length+' graded'}
$('who').value=s.who;$('who').oninput=e=>{s.who=e.target.value;keep()};
$('back').onclick=()=>{s.at=Math.max(0,s.at-1);keep();show()};
$('next').onclick=()=>{s.at=Math.min(d.rows.length-1,s.at+1);keep();show()};
$('save').onclick=()=>{const open=d.rows.findIndex(r=>!full(r));
 if(!s.who.trim()){alert('Enter your name first.');return}
 if(open>=0){alert('Row '+(open+1)+' has no complete grade.');s.at=open;show();return}
 const grades=d.rows.map(r=>({id:r.id,reviewer:s.who.trim(),...s.g[r.id]}));
 const out={kind:'human',reviewer:s.who.trim(),...d.binding,grades};
 const a=document.createElement('a');a.download=d.file;
 a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));
 a.click()};show()</script></html>"""


def page(
    rows: Sequence[Mapping[str, Any]],
    *,
    kind: str,
    binding: Mapping[str, str],
    file: str,
) -> str:
    """``binding`` ties the saved file to the exact bytes or packets that were graded."""
    audit = kind == "audit"
    data = {
        "rows": list(rows),
        "fields": AUDIT if audit else REPLIES,
        "sections": [
            ["question", "What the student sees" if audit else "Question"],
            ["key_points", "Key points of a right answer"],
            ["severe_errors", "Severe errors to look for"],
            ["answer", "The answer to audit"],
            ["reply", "The reply to grade"],
        ],
        "binding": dict(binding),
        "digest": next(iter(binding.values())),
        "file": file,
    }
    intro = (
        "Grade every row. Judge only what the answer says. Your grades stay in this browser until "
        "you save the file."
    )
    raw = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    title = "Corpus audit" if audit else "Reply grading"
    return _PAGE.replace("__TITLE__", title).replace("__INTRO__", intro).replace("__DATA__", raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("audit", "replies"))
    parser.add_argument("packet", type=Path)
    parser.add_argument("--binding", required=True, help="NAME=SHA256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    name, _, digest = args.binding.partition("=")
    file = "audit-review.json" if args.kind == "audit" else "human.json"
    text = page(
        json.loads(args.packet.read_bytes()), kind=args.kind, binding={name: digest}, file=file
    )
    args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

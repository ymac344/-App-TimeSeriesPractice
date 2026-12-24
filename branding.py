"""TimeSeriesPractice presentation inspired by the University of Rochester Brand Center."""

from urllib.parse import quote

NAVY = "#001E5F"
BLUE = "#003EFF"
GOLD = "#FFC200"
SKY = "#B7D3FF"
BLUES = ["#F2F6FF", SKY, "#66A2FF", "#0066FD", NAVY]

ARTWORK = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 150" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    <path d="M68 150L218 0H480V150Z" fill="#021bc3"/>
    <path d="M152 150L302 0H480V150Z" fill="#003eff"/>
    <path d="M295 150L445 0H480V150Z" fill="#0066fd"/>
    <path d="M391 150L480 61V150Z" fill="#66a2ff"/>
    <path d="M16 132C109 130 124 63 217 72S312 98 434 9" stroke="#ffd82b" stroke-width="4" fill="none"/>
    <g fill="#fff">
      <circle cx="72" cy="107" r="4"/><circle cx="103" cy="121" r="4"/>
      <circle cx="147" cy="73" r="4"/><circle cx="174" cy="93" r="4"/>
      <circle cx="206" cy="50" r="4"/><circle cx="236" cy="91" r="4"/>
      <circle cx="277" cy="66" r="4"/><circle cx="296" cy="97" r="4"/>
      <circle cx="321" cy="53" r="4"/><circle cx="365" cy="71" r="4"/>
      <circle cx="392" cy="20" r="4"/><circle cx="418" cy="41" r="4"/>
    </g>
  </svg>"""

STYLES = """
<style>
.block-container {max-width:1420px}
h2, h3 {letter-spacing:-.025em}
[data-testid="stMetric"] {
    background:#f2f6ff; border-top:3px solid #003eff; border-radius:4px; padding:14px 18px
}
[data-testid="stSidebar"] h3 {color:#ffd82b; line-height:1.22}
[data-testid="stCaptionContainer"] {opacity:1 !important}
[data-testid="stCaptionContainer"] p {color:#3f547b}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#d7e6ff; font-size:12px}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding-block:3px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
    color:#ffd82b; font-weight:700
}
[data-testid="stSidebar"] [data-testid="stDownloadButton"] button {
    background:#ffd82b; color:#001e5f; border-color:#ffd82b; font-weight:650
}
[data-testid="stSidebar"] [data-testid="stDownloadButton"] button:hover {
    background:#ffe95f; border-color:#ffe95f
}
.mp-banner {
    container-type:inline-size; display:flex; align-items:center; position:relative; isolation:isolate; overflow:hidden;
    background:#001e5f; color:white; border-bottom:5px solid #ffd82b;
    min-height:146px; padding:24px clamp(20px,3vw,40px)
}
.mp-banner h1 { overflow-wrap:anywhere;
    font:700 clamp(30px,3.5vw,48px)/1.12 Georgia,serif;
    letter-spacing:-.035em; margin:0; padding:0; color:white
}
.mp-banner p {margin:7px 0 0; color:white; line-height:1.45; font-size:16px}
.mp-banner span {position:absolute; right:0; top:0; height:100%; width:46%; z-index:-1; background:url("data:image/svg+xml,ARTWORK") center right / 100% 100% no-repeat}
.callout {border-left:4px solid #ffd82b; padding:12px 18px; background:#f2f6ff; line-height:1.55}
@container (max-width:650px) {
    .mp-banner span {width:32%}
    .mp-banner div {max-width:74%}
}
@media(max-width:600px) { .mp-banner {min-height:0; padding:18px} }
@container (max-width:410px) {
    .mp-banner div {max-width:none}
    .mp-banner span {display:none}
    .mp-banner p {font-size:14px}
}
</style>
""".replace("ARTWORK", quote(ARTWORK))

# A decorative fitted curve and points over interlocking chevrons.
BANNER = """
<div class="mp-banner">
  <div><h1>TimeSeriesPractice</h1><p>Explore demand, compare forecasts, and plan ahead.</p></div>
  <span aria-hidden="true"></span>
</div>
"""

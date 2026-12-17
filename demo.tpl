<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; form-action 'none'; base-uri 'none'">
<title>Маркеры стресса · локальная демонстрация</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f4;color:#252525;font-family:Arial,sans-serif}
main{max-width:1060px;margin:auto;padding:28px 34px}
header{display:flex;align-items:center;justify-content:space-between;border-top:4px solid #a00000;padding-top:18px}
h1{font-size:30px;font-weight:600;letter-spacing:-.7px;margin:0}header span{font-size:16px;color:#625b5a}
p{font-size:17px;line-height:1.45;margin:12px 0}
#bar{display:flex;gap:8px;flex-wrap:wrap;margin:23px 0 16px}
button{border:1px solid #bcb8b5;background:white;padding:11px 15px;border-radius:4px;font-size:16px;cursor:pointer;color:#292625}
button:focus-visible,textarea:focus-visible{outline:2px solid #286478;outline-offset:3px}
button:hover,.active{background:#ffefef;color:#970000;border-color:#a00000}
#run{background:#a00000;color:#fff;border-color:#a00000;margin-right:8px}
.grid{display:grid;grid-template-columns:1.15fr 1fr;gap:24px}
.box{padding:21px 23px;border:1px solid #d6d4d1;background:white;border-radius:5px}
label,.label{font-weight:bold;font-size:16px;display:block;margin-bottom:12px}
textarea{display:block;width:100%;height:160px;font-size:19px;line-height:1.42;resize:vertical;color:#212121;padding:11px;border:1px solid #b5b5b5;margin-bottom:14px}
#status{font-size:24px;font-weight:bold;color:#8f0000;margin:0;line-height:1.15}
#score{font-variant-numeric:tabular-nums;font-weight:bold;font-size:19px;color:#282828}
#rail{height:13px;width:100%;background:linear-gradient(to right,#a8bcc2 0% 44.254%,#f0ca7a 44.254% 55.746%,#c68787 55.746% 100%);position:relative;margin:20px 0 7px}
#marker{position:absolute;background:#222;height:25px;width:4px;top:-6px}
.axis{display:flex;justify-content:space-between;font-size:15px;color:#555}
.note{font-size:16px;color:#494949;line-height:1.4;margin-top:16px}footer{margin-top:19px;font-size:16px;line-height:1.4}
@media(max-width:760px){.grid{grid-template-columns:1fr}main{padding:18px}header{display:block}h1{font-size:26px}}
</style></head>
<body><main>
<header><h1>Маркеры стресса в тексте</h1><span>СПбГУ · Демонстрация без сети</span></header>
<p>Пример классификации английского текста по разметке Dreaddit. Не вводите личные данные.</p>
<div id="bar"><button class="example">Беспокойство</button><button class="example">Выходные</button><button class="example">Неясный контекст</button></div>
<div class="grid"><section class="box"><label for="input">Текст на английском языке</label><textarea id="input" spellcheck="false" autocomplete="off" maxlength="4000" placeholder="Выберите пример или напишите свой текст."></textarea>
<button id="run">Проверить</button><button id="clear">Очистить</button></section>
<section class="box" aria-live="polite"><div class="label">Решение модели</div><div id="status">Введите текст</div><p id="score"></p>
<div id="scale" hidden><div id="rail"><span id="marker"></span></div><div class="axis"><span>0</span><span>Зона отказа</span><span>1</span></div></div>
<div class="note" id="why">Порог выбран на обучающей выборке. Значение шкалы не является вероятностью заболевания.</div></section></div>
<footer>Это учебная модель, а не диагностика или служба помощи. Отсутствие сигнала не доказывает, что человек в безопасности. Страница не передаёт и не сохраняет введённый текст.</footer>
</main><script>
const model=__WEIGHTS__;
const examples=["I feel overwhelmed and anxious. I can't sleep because I keep worrying about tomorrow. I am so scared and exhausted that I don't know what to do anymore.", "We spent the weekend building a shelf. My friend brought the tools and we finished the project on Sunday. Now there is space for my books.", "My exam is tomorrow and I have been studying at home all week. I wonder how it will go."];
const $=id=>document.getElementById(id);

async function sha(s){

 const a=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s));
 const b=Array.from(new Uint8Array(a).slice(0,10),x=>x.toString(16).padStart(2,'0')).join('');return b
}
async function predict(s){
 const tok=s.toLowerCase().match(/[a-z]+/g)||[],counts=new Map();
 for(const x of tok.concat(tok.slice(1).map((w,i)=>tok[i]+' '+w)))counts.set(x,(counts.get(x)||0)+1);
 let dot=0,r2=0,n=0; const pairs=Array.from(counts), codes=await Promise.all(pairs.map(([k])=>sha(k)));
 for(let j=0;j<pairs.length;j++){let v=model.w[codes[j]];if(!v)continue;let x=(1+Math.log(pairs[j][1]))*v[0];dot+=x*v[1];r2+=x*x;n++}
 const p=1/(1+Math.exp(-(model.b+(r2?dot/Math.sqrt(r2):0))));
 return {n,p}
}
let job=0;function reset(msg){job++;$('status').dataset.ready='no';$('status').textContent=msg;$('score').textContent='';$('scale').hidden=true;$('why').textContent='Порог выбран на обучающей выборке. Значение шкалы не является вероятностью заболевания.'}
async function run(){
 const t=$('input').value.trim();reset('Вычисление…');const rev=job;
 if(!t||/[А-Яа-яЁё]/.test(t)||!(t.match(/[A-Za-z]+/g)||[]).length){reset('Нужен английский текст');return}
 if(!window.crypto?.subtle){reset('Откройте файл в современном браузере с Web Crypto.');return}
 let {n,p}=await predict(t);if(job!==rev)return;
 if(!n){reset('Нет известных признаков');return}
 const defer=Math.abs(p-.5)<model.tau;
 $('status').textContent=defer?'Нужна ручная проверка':p>=.5?'Есть маркеры стресса':'Маркеры не выявлены';
 $('score').textContent='Оценка модели: '+p.toFixed(3).replace('.',',');
 $('scale').hidden=false;$('marker').style.left='calc('+100*p+'% - 2px)';
 $('why').textContent=defer?'Оценка попала между 0,443 и 0,557. Модель не присваивает метку. Для решения стоит проверить контекст.':'Оценка вне зоны отказа (0,443; 0,557). Это сходство с размеченными текстами, а не вывод о состоянии автора.';
 $('status').dataset.ready='yes'
}
const btns=Array.from(document.querySelectorAll('.example'));
function clearActive(){btns.forEach(b=>b.classList.remove('active'))}
btns.forEach((b,i)=>b.onclick=()=>{clearActive();b.classList.add('active');$('input').value=examples[i];run()});
$('input').oninput=()=>{clearActive();reset('Текст изменён')};$('run').onclick=run;
$('clear').onclick=()=>{$('input').value='';clearActive();reset('Введите текст');$('input').focus()}
</script></body></html>

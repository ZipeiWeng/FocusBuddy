const film = document.querySelector('#movie');
const toggle = document.querySelector('#play');
const action = document.querySelector('#action');
const scene = document.querySelector('#scene');
const error = document.querySelector('#error');
const chapters = [...document.querySelectorAll('.chapters a')];
const initial = scene.textContent;
function refresh() {
  const active = !film.paused && !film.ended;
  toggle.classList.toggle('is-playing',active);
  action.textContent = active ? 'Pause film' : film.ended ? 'Replay film' : film.currentTime ? 'Resume film' : 'Play the film';
  let current = null;
  for (const link of chapters) {
    if (film.currentTime >= Number(link.dataset.at)) current = link;
  }
  let next = initial;
  for (const link of chapters) {
    if (link === current && (active || film.currentTime > 0) && !film.ended) {
      link.setAttribute('aria-current','true');
      next = link.firstElementChild.textContent + ' · ' + link.lastChild.textContent;
    } else link.removeAttribute('aria-current');
  }
  if (scene.textContent !== next) scene.textContent = next;
}
function play() {
  error.hidden = true;
  film.play().catch(e => { if (e.name !== 'AbortError') error.hidden = false; refresh(); });
}
toggle.addEventListener('click', () => { if (film.paused) play(); else film.pause(); });
for (const link of document.querySelectorAll('a[data-at]')) {
  link.addEventListener('click',ev=>{
    if (ev.ctrlKey || ev.metaKey || ev.altKey || ev.shiftKey || ev.button > 0) return;
    ev.preventDefault();
    film.currentTime = Number(link.dataset.at);
    play();
    const bounds = film.getBoundingClientRect();
    if (bounds.top < 0 || bounds.bottom > window.innerHeight) film.scrollIntoView({block:'center'});
  });
}
for (const event of ['play','pause','ended','timeupdate','seeked']) film.addEventListener(event,refresh);
film.addEventListener('error',()=>{error.hidden=false;});
refresh();

// Copy BibTeX to clipboard
function copyBibTeX() {
  const code = document.getElementById('bibtex-code');
  const button = document.querySelector('.copy-bibtex-btn');
  const label = button.querySelector('.copy-text');
  const done = function () {
    button.classList.add('copied');
    label.textContent = 'Copied';
    setTimeout(function () {
      button.classList.remove('copied');
      label.textContent = 'Copy';
    }, 2000);
  };
  navigator.clipboard.writeText(code.textContent).then(done).catch(function () {
    const area = document.createElement('textarea');
    area.value = code.textContent;
    document.body.appendChild(area);
    area.select();
    document.execCommand('copy');
    document.body.removeChild(area);
    done();
  });
}

function scrollToTop() {
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

window.addEventListener('scroll', function () {
  const button = document.querySelector('.scroll-to-top');
  button.classList.toggle('visible', window.pageYOffset > 300);
});

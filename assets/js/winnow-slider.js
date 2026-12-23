// The keep slider in the Winnow post: shrink OLMoE's experts and watch its real GSM8K answers change.
// Data: assets/data/winnow-slider.json (expert widths from the released model configs, answers and
// scores from the eval logs in huggingface.co/hbfreed/variable-reap-archive).
(function () {
  var root = document.getElementById('winnow-slider');
  if (!root) return;

  var KEEPS = [100, 75, 50, 25];
  var LAYERS = 16, EXPERTS = 64, CELL = 11, BAR = 9, ROW = 16, FULL = 13;
  var data = null, picked = 0;

  // Built here rather than in the post, so RSS readers don't get a set of dead controls.
  var HTML = '<div class="controls">'
    + '<label>Channels kept <input type="range" min="0" max="3" step="1" value="0" data-keep> <output data-kept></output></label>'
    + '<label><input type="radio" name="winnow-method" value="w" checked> Winnow</label>'
    + '<label><input type="radio" name="winnow-method" value="r"> REAP</label>'
    + '<label><input type="checkbox" data-healed> After healing</label></div>'
    + '<div class="experts" data-experts></div>'
    + '<p data-score aria-live="polite"></p>'
    + '<div class="questions" data-questions role="group" aria-label="Pick a question"></div>'
    + '<p class="question" data-question></p><blockquote data-answer></blockquote><p data-verdict></p>'
    + '<p class="note">Real answers from OLMoE, pruned using general text. These are the first 24 questions in the GSM8K test set '
    + 'with 200 characters or fewer. […] marks a long answer cut short. Healed answers come from one run, so those scores differ a little from the tables.</p>';

  function $(name) { return root.querySelector('[data-' + name + ']'); }
  function el(tag, attrs, text) {
    var svg = /^(svg|g|path|title|rect)$/.test(tag);
    var node = svg ? document.createElementNS('http://www.w3.org/2000/svg', tag) : document.createElement(tag);
    for (var k in attrs) node.setAttribute(k, attrs[k]);
    if (text != null) node.textContent = text;
    return node;
  }

  function setting() {
    var keep = KEEPS[+$('keep').value];
    var reap = root.querySelector('input[name="winnow-method"]:checked').value === 'r';
    var healed = $('healed').checked && keep < 100;
    return {
      keep: keep, reap: reap, healed: healed,
      key: keep === 100 ? '100' : (reap ? 'r' : 'w') + keep + (healed ? 'h' : ''),
      name: keep === 100 ? 'The original model' : (reap ? 'REAP' : 'Winnow') + ', ' + keep + '% kept' + (healed ? ', healed' : '')
    };
  }

  // One row per layer, one bar per expert, widest first. Bar height is the share of the expert that is left.
  function drawExperts(s) {
    var fig = $('experts');
    fig.replaceChildren();
    if (s.reap && s.keep < 100) {
      fig.append(el('p', {}, 'REAP deletes whole experts, so every expert it keeps is still full size.'));
      return;
    }
    var rows = s.keep === 100 ? null : data.widths[s.keep];
    var gone = 0, full = 0;
    var svg = el('svg', { viewBox: '0 0 ' + EXPERTS * CELL + ' ' + LAYERS * ROW, role: 'img' });
    for (var l = 0; l < LAYERS; l++) {
      var d = '', left = 0, whole = 0, base = l * ROW + FULL + 1;
      for (var e = 0; e < EXPERTS; e++) {
        var w = rows ? +rows[l][e] : 8;
        if (!w) continue;
        left++;
        if (w === 8) whole++;
        var h = FULL * w / 8;
        d += 'M' + e * CELL + ' ' + base + 'v' + -h + 'h' + BAR + 'v' + h + 'z';
      }
      gone += EXPERTS - left;
      full += whole;
      var row = el('g', {});
      row.append(el('title', {}, 'Layer ' + (l + 1) + ': ' + left + ' of 64 experts left, ' + whole + ' at full size'));
      row.append(el('rect', { x: 0, y: l * ROW, width: EXPERTS * CELL, height: ROW, fill: 'transparent' }));
      row.append(el('path', { d: d }));
      svg.append(row);
    }
    var total = LAYERS * EXPERTS;
    var words = rows
      ? 'Of ' + total.toLocaleString('en-US') + ' experts, ' + gone + ' are gone and ' + full + ' are still full size.'
      : 'All ' + total.toLocaleString('en-US') + ' experts, full size.';
    svg.setAttribute('aria-label', words);
    fig.append(svg, el('p', {}, words + ' Each row is a layer and each bar is an expert, widest first.'));
  }

  function drawQuestions(s) {
    var right = 0;
    [].forEach.call($('questions').children, function (b, i) {
      var ok = data.questions[i].r[s.key][0] === 1;
      right += ok;
      b.textContent = ok ? '✓' : '✕';
      b.className = ok ? 'right' : 'wrong';
      b.setAttribute('aria-pressed', i === picked);
      b.setAttribute('aria-label', 'Question ' + (i + 1) + ', ' + (ok ? 'right' : 'wrong'));
    });
    $('score').textContent = s.name + ': ' + right + ' of these ' + data.questions.length + ' right, and '
      + (data.scores[s.key] * 100).toFixed(1) + '% on all 1,319 GSM8K test questions.';
    var q = data.questions[picked], r = q.r[s.key];
    $('question').textContent = q.q;
    $('answer').textContent = r[1] || '(It wrote nothing.)';
    $('verdict').textContent = (r[0] ? '✓ Right' : '✕ Wrong') + '. The answer is ' + q.a + '.';
  }

  function draw() {
    var s = setting(), atFull = s.keep === 100;
    $('kept').textContent = s.keep + '%';
    $('keep').setAttribute('aria-valuetext', s.keep + '% of channels kept');
    $('healed').disabled = atFull;
    root.querySelectorAll('input[name="winnow-method"]').forEach(function (i) { i.disabled = atFull; });
    drawExperts(s);
    drawQuestions(s);
  }

  function start() {
    fetch(root.getAttribute('data-src'), { priority: 'low' }).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    }).then(function (json) {
      data = json;
      root.innerHTML = HTML;
      data.questions.forEach(function (q, i) {
        var b = el('button', { type: 'button' });
        b.addEventListener('click', function () { picked = i; drawQuestions(setting()); });
        $('questions').append(b);
      });
      root.addEventListener('input', draw);
      draw();
    }).catch(function () { root.remove(); });        // the tables below say the same thing in numbers
  }

  start();
})();

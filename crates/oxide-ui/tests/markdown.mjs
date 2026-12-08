import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const source = readFileSync(new URL('../assets/markdown.js', import.meta.url), 'utf8');
const moduleUrl = `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`;
const { markdownToHtml, safeUrl } = await import(moduleUrl);

const script = markdownToHtml('<script>window.pwned = true</script>');
assert.ok(!script.includes('<script'), 'raw script tag must not pass through');
assert.ok(script.includes('&lt;script&gt;'), 'escaped script text should be visible');

const image = markdownToHtml('<img src=x onerror=alert(1)>');
assert.ok(!image.includes('<img'), 'raw img tag must not pass through');
assert.ok(image.includes('&lt;img'), 'escaped img text should be visible');

const quotes = markdownToHtml('[click](https://example.com/" onmouseover="alert(1))');
assert.ok(!quotes.includes('onmouseover="'), 'attributes must not break out of links');
assert.ok(quotes.includes('&quot;'), 'quotes in URLs must be escaped');

for (const payload of [
  '[x](javascript:alert(1))',
  '[x](data:text/html,<script>alert(1)</script>)',
  '[x](file:///etc/passwd)',
  '[x](https://user:pass@example.com/)',
  '[x](https://example.com/ space)',
]) {
  const html = markdownToHtml(payload);
  assert.ok(!html.includes('href='), `${payload} must not become a link`);
}

const allowed = markdownToHtml('[docs](https://example.com/a?x=1&y=2)');
assert.ok(allowed.includes('href="https://example.com/a?x=1&amp;y=2"'), 'https links survive escaped');
assert.equal(safeUrl('javascript:alert(1)'), null);
assert.equal(safeUrl('http://example.com/'), 'http://example.com/');

const code = markdownToHtml('```js"><img src=x>\nalert(1)\n```');
assert.ok(!code.includes('<img'), 'fenced code must not emit raw HTML');
assert.ok(code.includes('alert(1)'), 'fenced code content stays readable');

console.log('markdown sanitizer tests passed');

'use strict';
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { test } = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const { spawnSync } = require('node:child_process');

const workflow = fs.readFileSync(path.join(__dirname, '../.github/workflows/bastion-bases.yml'), 'utf8');
const script = workflow.split("node <<'NODE'\n")[1].split('\n          NODE')[0];
const pair = crypto.generateKeyPairSync('rsa', {modulusLength: 2048});
const pub = pair.publicKey.export({type: 'spki', format: 'der'}).toString('base64');
const link = 'https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3Abc_';
const vid = 'abcdefghijk';
const thumb = 'https://i.ytimg.com/vi/' + vid + '/hqdefault.jpg';
const base = {version: 1, entries: {tg_item: {link, th: 'TH19'}}};
const catalog = {v: 2, items: {[vid]: {links: [[link, 40]], thumb, dur: 100}}};

function generate(t, index, cat, frames = {}, fail = false) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'export-test-'));
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  const write = (name, body) => {
    const file = path.join(dir, name);
    fs.mkdirSync(path.dirname(file), {recursive: true});
    fs.writeFileSync(file, body);
  };
  if (index) write('base_index/meta.json', JSON.stringify(index));
  if (cat) write('yt_catalog/catalog.json', JSON.stringify(cat));
  for (const [hash, bytes] of Object.entries(frames)) write('base_index/bastion_frames/' + hash + '.jpg', bytes);
  const run = spawnSync(process.execPath, ['-e', script], {
    cwd: dir, encoding: 'utf8', env: {PUBLIC_KEY: pub, BASTION_EVENT: 'workflow_run'}
  });
  const result = path.join(dir, 'bastion-bases.json');
  if (fail) {
    assert.notEqual(run.status, 0);
    assert.equal(fs.existsSync(result), false);
    return;
  }
  assert.equal(run.status, 0, run.stderr);
  const packet = JSON.parse(fs.readFileSync(result, 'utf8'));
  assert.equal(packet.format, 'bastion-encrypted-1');
  const key = crypto.privateDecrypt({key: pair.privateKey, oaepHash: 'sha256',
    padding: crypto.constants.RSA_PKCS1_OAEP_PADDING}, Buffer.from(packet.wrapped, 'base64'));
  const aes = crypto.createDecipheriv('aes-256-gcm', key, Buffer.from(packet.iv, 'base64'));
  const data = Buffer.from(packet.data, 'base64');
  aes.setAuthTag(data.subarray(-16));
  const parsed = JSON.parse(Buffer.concat([aes.update(data.subarray(0, -16)), aes.final()]));
  assert.equal(parsed.format, 'bastion-base-feed-1');
  return parsed;
}

test('Invalid, missing, stale and incomplete caches cannot publish an artifact', t => {
  for (const [b,c] of [[null,catalog], [base,null], [{...base,building:true},catalog],
                      [{...base,version:2},catalog], [base,{...catalog,v:3}],
                      [{...base,catalog_counts:{items:2}},catalog], [{version:1,entries:{}},catalog]]) {
    generate(t,b,c,{},true);
  }
});

test('Valid layouts survive HTML escaping and hidden suffixes, including a final underscore', t => {
  const dirty = link.replace('&id=', '&amp;id=') + '\u2060';
  const entries = {
    tg_valid: {link: dirty, jump:'file:private', img:'file:private', other:'private'},
    bad: {link: link.replace('OpenLayout', 'Other')}, dup: {link:link+'&id=TH19:second'},
    wrong: {link:link.replace('.com/', '.com.example/')}, lower: {link:link.replace('TH19','TH18')}
  };
  const out = generate(t, {version:1, entries}, {...catalog, tg_items:{one:{links:[dirty]}}});
  assert.deepEqual(out.entries, {tg_valid:{link}});
  assert.deepEqual(out.tg_items.one.links, [link]);
  assert.equal(out.items[vid].thumb, thumb);
  assert.deepEqual(out.items[vid].links, [[link,40]]);
  assert.equal(out.items[vid].dur, 100);
  assert(!JSON.stringify(out).includes('private'));
});

test('Mixed town halls and overviews never become confirmed photos by filtering', t => {
  const links = [[link, 0], [link.replace('TH19','TH18'), 50]];
  const entries = {['yt_'+vid+'_t']:{link, img:thumb}, ['yt_'+vid+'_f1']:{link, img:thumb},
                   'tg_test-5-0':{link, th:'TH19'}};
  const cat = {items:{[vid]:{links,thumb,dur:100}}, tg_items:{'test-5':{links:links.map(v=>v[0])}}};
  const out = generate(t,{version:1,entries},cat);
  assert(out.entries['yt_'+vid+'_t'].video_only);
  assert(out.entries['yt_'+vid+'_f1'].guess);
  assert(out.entries['tg_test-5-0'].guess);
  assert(!out.items[vid].thumb);
  assert(!JSON.stringify(out).includes('TH18'));
  assert.deepEqual(out.tg_items, {});
});

test('Only public, unambiguous and verified stills are attached', t => {
  const jpeg = Buffer.concat([Buffer.from([255,216,255]), Buffer.alloc(96), Buffer.from([255,217])]);
  const digest = crypto.createHash('sha256').update(jpeg).digest('hex');
  const e = {link, th:'TH19', bastion_time:Date.now()/1000, bastion_sha:digest};
  const other = 'a'.repeat(64);
  const entries = {tg_maybe:{...e,guess:true}, m_private:e, x_wrong:{...e,bastion_sha:other}, tg_ok:e};
  const out = generate(t, {version:1,entries}, catalog, {[digest]:jpeg,[other]:jpeg});
  assert.equal(out.entries.tg_ok.crop, jpeg.toString('base64'));
  assert.equal(Object.values(out.entries).filter(e=>e.crop).length, 1);
});

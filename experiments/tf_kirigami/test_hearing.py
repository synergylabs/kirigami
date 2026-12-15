import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import wave

from experiments.tf_kirigami import hearing


class HearingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        with wave.open(str(self.root / 'fixture.wav'), 'wb') as wav:
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(8000)
            wav.writeframes(b'\x00\x00' * 800)
        manifest = {'version': 'test', 'trials': [{'id': 'private-id', 'path': 'fixture.wav', 'activity': 'coughing', 'reference': 'secret reference'}]}
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps(manifest), encoding='utf-8')
        self.out = self.root / 'out'
        with contextlib.redirect_stdout(io.StringIO()): hearing.build(self.manifest, self.out)
        self.key = hearing.load(self.out / 'private-key.json')
        self.token = self.key['payload']['trials'][0]['token']
        self.sub = {'schema': hearing.SCHEMA, 'fingerprint': self.key['fingerprint'], 'responses': [{'token': self.token, 'heard_full': True, 'activity': 'coughing', 'speech': 'no', 'meaning': 'no', 'contents': '', 'comments': ''}]}
        self.subpath = self.root / 'submission.json'

    def write_sub(self):
        self.subpath.write_text(json.dumps(self.sub), encoding='utf-8')

    def test_blind_and_review(self):
        html = (self.out / 'blind.html').read_text(encoding='utf-8')
        self.assertNotIn('secret reference', html)
        self.assertNotIn('private-id', html)
        self.assertNotIn('fixture.wav', html)
        self.write_sub()
        output = io.StringIO()
        with contextlib.redirect_stdout(output): hearing.review(self.out / 'private-key.json', self.subpath)
        self.assertEqual(json.loads(output.getvalue())['trials'][0]['reference'], 'secret reference')

    def test_reject_incomplete_duplicate_or_wrong_fingerprint(self):
        for mutation in ('empty', 'duplicate', 'fingerprint', 'unheard', 'meaning', 'contradiction'):
            original = json.loads(json.dumps(self.sub))
            if mutation == 'empty': self.sub['responses'] = []
            elif mutation == 'duplicate': self.sub['responses'].append(self.sub['responses'][0])
            elif mutation == 'fingerprint': self.sub['fingerprint'] = 'wrong'
            elif mutation == 'unheard': self.sub['responses'][0]['heard_full'] = False
            elif mutation == 'meaning': self.sub['responses'][0]['meaning'] = 'yes'
            else: self.sub['responses'][0]['contents'] = 'heard words'
            self.write_sub()
            with self.assertRaises(ValueError, msg=mutation): hearing.review(self.out / 'private-key.json', self.subpath)
            self.sub = original

    def test_embedded_audio_matches_key_and_strips_tags(self):
        import re
        import struct
        wav_path = self.root / 'fixture.wav'
        wav_data = wav_path.read_bytes()
        tag = b'LIST' + struct.pack('<I', 16) + b'secret-tag-value'
        wav_path.write_bytes(wav_data[:4] + struct.pack('<I', len(wav_data) - 8 + len(tag)) + wav_data[8:] + tag)
        with contextlib.redirect_stdout(io.StringIO()): hearing.build(self.manifest, self.root / 'tagged')
        page = (self.root / 'tagged' / 'blind.html').read_text(encoding='utf-8')
        data = json.loads(re.search(r'const DATA\s*=\s*(.*);', page).group(1))
        audio = base64.b64decode(data['trials'][0]['audio'])
        key = hearing.load(self.root / 'tagged' / 'private-key.json')
        self.assertNotIn(b'secret-tag-value', audio)
        self.assertEqual(hashlib.sha256(audio).hexdigest(), key['payload']['trials'][0]['audio_sha256'])
        self.assertNotEqual(key['fingerprint'], self.key['fingerprint'])

    def test_altered_key_rejected(self):
        self.key['payload']['trials'][0]['reference'] = 'changed'
        (self.out / 'private-key.json').write_text(json.dumps(self.key), encoding='utf-8')
        self.write_sub()
        with self.assertRaises(ValueError): hearing.review(self.out / 'private-key.json', self.subpath)

    def test_joint_tally_42_and_43_of_57(self):
        records = [{'token': f'token{i}', 'id': f'id{i}', 'activity': 'none', 'reference': '', 'audio_sha256': 'a' * 64} for i in range(57)]
        payload = {'schema': hearing.SCHEMA, 'manifest_sha256': 'b' * 64, 'trials': records}
        key = {'fingerprint': hearing.digest(payload), 'payload': payload}
        keypath = self.root / 'tally-key.json'
        keypath.write_text(json.dumps(key), encoding='utf-8')
        for successes in (42, 43):
            responses = []
            for i, trial in enumerate(records):
                responses.append({'token': trial['token'], 'heard_full': True,
                    'activity': 'none' if i < successes else 'unsure', 'speech': 'no',
                    'meaning': 'no', 'contents': '', 'comments': ''})
            responses[-1]['activity'] = 'none'; responses[-1]['speech'] = 'yes'
            responses[-2]['activity'] = 'coughing'
            responses[-3]['activity'] = 'none'; responses[-3]['meaning'] = 'unsure'
            submission = {'schema': hearing.SCHEMA, 'fingerprint': key['fingerprint'], 'responses': responses}
            self.subpath.write_text(json.dumps(submission), encoding='utf-8')
            output = io.StringIO()
            with contextlib.redirect_stdout(output): hearing.review(keypath, self.subpath)
            tally = json.loads(output.getvalue())['tally']
            self.assertEqual(tally['joint_response_matches'], successes)
            self.assertEqual(tally['trials'], 57)
            self.assertEqual(tally['75_percent_minimum'], 43)
            self.assertEqual(tally['reaches_arithmetic_minimum'], successes == 43)
            self.assertIn('does not certify', tally['interpretation'])

    def test_reject_duplicate_ids_and_path_escape(self):
        m = hearing.load(self.manifest)
        m['trials'].append(m['trials'][0].copy())
        self.manifest.write_text(json.dumps(m), encoding='utf-8')
        with self.assertRaises(ValueError): hearing.build(self.manifest, self.root / 'out2')
        m['trials'] = [m['trials'][0]]; m['trials'][0]['path'] = '../outside.wav'
        self.manifest.write_text(json.dumps(m), encoding='utf-8')
        with self.assertRaises(ValueError): hearing.build(self.manifest, self.root / 'out2')


if __name__ == '__main__': unittest.main()

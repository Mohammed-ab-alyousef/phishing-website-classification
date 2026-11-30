import unittest
from personal.url_features import analyze_url,PublicSuffix


class URLInputChecks(unittest.TestCase):
    def test_only_public_web_urls(self):
        for value in ['', 'javascript:alert(1)','file:///etc/passwd','http://127.0.0.1/','https://192.168.1.1/',
                      'http://[::1]/','http://localhost/','http://192.0.2.4/','https://x.invalid/','https://bad domain.com/']:
            with self.subTest(value=value),self.assertRaises(ValueError):analyze_url(value)

    def test_credentials_and_query_values_removed(self):
        result=analyze_url('https://bank.example.com:secret@attacker.org/login?token=abc123&user=alice#secret')
        self.assertEqual(result['host'],'attacker.org')
        self.assertEqual(result['model_text'],'attacker.org/login?token&user')
        self.assertNotIn('abc123',str(result));self.assertNotIn('alice',str(result));self.assertNotIn('secret',str(result))
        self.assertIn('userinfo',[r['code'] for r in result['flags']])

    def test_defanged_and_missing_protocol(self):
        self.assertEqual(analyze_url('hxxps://www[.]wikipedia[.]org/')['host'],'www.wikipedia.org')
        self.assertTrue(analyze_url('www.wikipedia.org')['assumed_https'])

    def test_psl_grouping_exact_wildcard_exception(self):
        psl=PublicSuffix('com\nuk\nco.uk\n*.ck\n!www.ck')
        self.assertEqual(psl.domain('mail.example.co.uk'),'example.co.uk')
        self.assertEqual(psl.domain('a.b.ck'),'a.b.ck')
        self.assertEqual(psl.domain('mail.www.ck'),'www.ck')


if __name__=='__main__':unittest.main()

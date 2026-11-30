// Conservative URL adapter for Apps Script, where WHATWG URL is unavailable.
// Unsupported forms are sent for review; this adapter never visits a destination.
class GmailParsedURL {
  constructor(input) {
    const m = /^(https?):\/\/([^/?#]+)([^?#]*)(?:\?([^#]*))?(?:#.*)?$/i.exec(input);
    if (!m) throw Error('Unsupported URL form');
    this.protocol = m[1].toLowerCase() + ':';
    let authority = m[2];
    const at = authority.lastIndexOf('@');
    this.username = at >= 0 && authority.slice(0, at) ? 'present' : '';
    this.password = '';
    if (at >= 0) authority = authority.slice(at + 1);
    // Unicode hosts, IPv6, encoded hosts and unusual numeric IP forms need review.
    if (/[^\x21-\x7e]|[%\[\]]/.test(authority)) throw Error('Unsupported host form');
    const hp = /^([^:]+)(?::(\d+))?$/.exec(authority);
    if (!hp) throw Error('Unsupported authority');
    this.hostname = hp[1].toLowerCase();
    this.port = hp[2] === undefined ? '' : String(Number(hp[2]));
    if (this.port && Number(this.port) > 65535) throw Error('Unsupported port');
    if ((this.protocol === 'https:' && this.port === '443') ||
        (this.protocol === 'http:' && this.port === '80')) this.port = '';
    if (/^(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+))*$/i.test(this.hostname)) {
      if (!/^\d+\.\d+\.\d+\.\d+$/.test(this.hostname) ||
          this.hostname.split('.').some(x => Number(x) > 255 || (x.length > 1 && x[0] === '0')))
        throw Error('Unsupported IP form');
    }
    const query = m[4] === undefined ? '' : m[4];
    this.search = query ? '?' + query : '';
    const keys = query.split('&').filter(Boolean).map(pair =>
      decodeURIComponent(pair.split('=')[0].replace(/\+/g, ' ')));
    this.searchParams = {keys: () => keys.values()};
  }
}

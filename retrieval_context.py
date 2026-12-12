"""Local HTML headings and table references used for ranking only."""
from collections import defaultdict
from html.parser import HTMLParser
import re

TABLE_REF = re.compile(r'\bTable\s+([A-Z]?\.?\d+)\b', re.I)


class Headings(HTMLParser):
    def __init__(self):
        super().__init__()
        self.headings = {}
        self.active = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {'section', 'div'} and attrs.get('id'):
            self.container = attrs['id']
        if tag in {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}:
            self.active = (tag, attrs.get('id') or getattr(self, 'container', ''), [])

    def handle_data(self, data):
        if self.active:
            self.active[2].append(data)

    def handle_endtag(self, tag):
        if self.active and tag == self.active[0]:
            _, locator, parts = self.active
            if re.fullmatch(r'(?:S|A)\d+(?:\.[A-Za-z]+\d+)*', locator):
                self.headings[locator] = ' '.join(' '.join(parts).split())
            self.active = None


def build_context(rows, html):
    parser = Headings()
    parser.feed(html)
    references = defaultdict(list)
    for locator, body in rows:
        if not body.startswith('Table '):
            for number in TABLE_REF.findall(body):
                references[number.upper()].append((locator, body))
    result = {}
    indexed = list(rows)
    introductions = {}
    for index, (locator, body) in enumerate(indexed):
        parents = locator.split('.')
        if re.search(r'\.p\d+\.\d+$', locator) and '.I' not in locator and body.endswith(':'):
            introductions[tuple(parents[:-2])] = body[:500]
        intro = introductions.get(tuple(parents[:1]), '') if '.I' in locator else ''
        section = ' '.join(parser.headings.get('.'.join(parents[:i]), '')
                           for i in range(1, len(parents)))
        related = []
        if body.startswith('Table '):
            number = TABLE_REF.match(body)
            if number:
                related = [text[:700] for key, text in references[number[1].upper()]
                           if key.split('.')[0] == locator.split('.')[0]][:8]
        neighbors = [text[:350] for key, text in indexed[max(0,index-2):index+3]
                     if key != locator and key.split('.')[:2] == parents[:2]]
        result[locator] = {'heading': section.strip(), 'references': related, 'neighbors': neighbors, 'introduction': intro}
    return result

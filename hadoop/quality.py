"""Pure record rules shared by Hadoop workers and isolated unit tests."""
import re

def examine(table, raw, rules, refs=None):
    fields = raw.split('::')
    expected = {'users':5, 'movies':3, 'ratings':4}[table]
    errors, warnings = [], []
    complete = len(fields) == expected and all(x.strip() for x in fields)
    if len(fields) != expected:
        return dict(fields=fields, key='malformed:'+raw, complete=False,
                    valid=False, errors=['field_count'], warnings=[], changed=False, timestamp=None)
    f = [x.strip() for x in fields]
    if not complete: errors.append('missing_required')
    def number(index, minimum, maximum=None):
        if not re.fullmatch(r'[0-9]+', f[index]):
            errors.append('integer_field_'+str(index)); return None
        n = int(f[index])
        if n < minimum or (maximum is not None and n > maximum):
            errors.append('range_field_'+str(index))
        f[index] = str(n)
        return n
    ident = number(0, 1)
    timestamp = None
    if table == 'users':
        f[1] = f[1].upper()
        if f[1] not in ('M','F'): errors.append('gender_domain')
        age = number(2, 1)
        if age not in rules['ages']: errors.append('age_domain')
        number(3, 0, 20)
        if not re.fullmatch(r'[0-9]{5}(?:-[0-9]{4})?', f[4]):
            warnings.append('zip_format_unverified_retained')
    elif table == 'movies':
        genres = [g.strip() for g in f[2].split('|')]
        if any(g not in rules['genres'] for g in genres): errors.append('genre_domain')
        f[2] = '|'.join(dict.fromkeys(genres))
        year = re.search(r'\((\d{4})\)$', f[1])
        if not year or not 1870 <= int(year.group(1)) <= 2003:
            warnings.append('title_year_unverified_retained')
    else:
        movie = number(1, 1)
        number(2, 1, 5)
        timestamp = number(3, rules['timestamp_min'], rules['timestamp_max'])
        if refs is not None:
            if str(ident) not in refs['users']: errors.append('user_reference_unavailable')
            if str(movie) not in refs['movies']: errors.append('movie_reference_unavailable')
    key = ':'.join([f[0],f[1],f[3]]) if table == 'ratings' else f[0]
    return dict(fields=f, key=key, complete=complete, valid=not errors,
                errors=errors, warnings=warnings, changed=f != fields, timestamp=timestamp)

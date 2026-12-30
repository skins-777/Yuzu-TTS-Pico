# SPDX-License-Identifier: Apache-2.0
"""English pronunciation rules and punctuation tags."""
import re

def tokens(txt):
    return re.findall("[a-z]+(?:'[a-z]+)*|[.,!?;:—-]+",txt.lower().replace("’","'"))
def word_tags(text):
    result=[]
    for word in tokens(text):
        if word[0].isalpha():result.append([word,2])
        elif result:result[-1][1]=5 if '?' in word else 6 if '!' in word else 4 if '.' in word else 3
    if result and result[-1][1]<4:result[-1][1]=4
    return result

BARE=set("to can could would shall should will might may must do does did cannot can't couldn't wouldn't shouldn't won't don't doesn't didn't mustn't i'll we'll he'll she'll you'll they'll".split())
PAST=set("has have had having i've we've you've they've he'd she'd i'd we'd you'd they'd haven't hadn't hasn't was were been being".split())
SUBJECT=set("i you he she we they it".split())
MODIFIER=set("also always often sometimes usually never ever really already just probably still not only actually carefully rarely please".split())

def choose(left,right):
    """Return 'reed', 'red', or None for the prior dictionary fallback."""
    i=len(left)-1
    while i>=0 and left[i] in MODIFIER:i-=1
    if i>=0 and left[i] in SUBJECT:i-=1   # e.g. Have you ... / Did you ...
    if i>=0:
        verb=left[i]
        if verb in BARE:return 'reed'
        if verb in PAST:return 'red'
    if not left or left[-1] in {'please','let’s',"let's"}:return 'reed'
    around=' '+' '.join(left[-5:]+right[:8])+' '
    if any(cue in around for cue in (' yesterday ',' last night ',' last week ',' last year ',' ago ')):return 'red'
    if any(cue in around for cue in (' every day ',' each day ',' every morning ',' every night ',' every week ',' each night ',' usually ',' always ',' often ',' sometimes ')):return 'reed'
    return None

def route(text):
    # The frozen readers consume word-tagged phones only. Use homophones as
    # private dictionary keys so each occurrence has its own vowel, even in one line.
    chunks=re.split(r'([.,;:?!—]+|\b(?:but|and|then)\b)',text,flags=re.I)
    trace=[]
    for j in range(0,len(chunks),2):
        chunk=chunks[j]
        matches=list(re.finditer(r"[A-Za-z]+(?:['’][A-Za-z]+)*",chunk))
        words=[m.group().lower().replace("’","'") for m in matches]
        edits=[]
        for i,word in enumerate(words):
            if word!='read':continue
            key=choose(words[:i],words[i+1:])
            trace.append(key)
            if key=='reed':edits.append(matches[i].span())
        for a,b in reversed(edits):chunk=chunk[:a]+'reed'+chunk[b:]
        chunks[j]=chunk
    return ''.join(chunks),trace

ALT={'read':'R IY1 D','live':'L AY1 V','wind':'W AY1 N D','lead':'L EH1 D',
     'close':'K L OW1 Z','record':'R IH0 K AO1 R D','use':'Y UW1 Z',
     'present':'P R IY0 Z EH1 N T','object':'AH0 B JH EH1 K T'}
OBJECTS=set('the a this these your my his our its her their those both all it that another any some each every them'.split())
def select(text,lex):
    seq=word_tags(text)
    reads=iter(route(text)[1]) if any(w=='read' for w,t in seq) else iter([])
    left=[]
    for i,(w,t) in enumerate(seq):
        phones=lex[w]
        if w in ALT:
            a=left[-1] if left else ''
            b=seq[i+1][0] if t==2 and i+1<len(seq) else ''
            c=seq[i+2][0] if b and seq[i+1][1]==2 and i+2<len(seq) else ''
            j=len(left)-1
            while j>=0 and left[j] in MODIFIER:j-=1
            if j>=0 and left[j] in SUBJECT:j-=1
            verb=(j>=0 and left[j] in BARE) or a=='please'
            if w=='read':alt=next(reads)=='reed'
            elif w=='lead':
                alt=(b in {'pipe','pipes','pencil','paint','poisoning','metal','bullet','weights','weight','roof','sheet','ore','dust'}
                     or a in {'molten','heavy','pure','contains','contain','melted'} or left[-2:] in [['made','of'],['full','of']])
            elif w=='live':
                alt=(b in {'music','broadcast','show','performance','concert','audience','recording','radio','video','feed','animal','animals','wire','match'}
                    or a in {'went','go','going','broadcast','performing','performed','watch','watching','play','playing','streaming','is',"we're"} or (a=='it' and b!='in'))
                if verb and not b in {'music','concert','show','performance','broadcast','recording','radio','audience','video','feed','stream'}:alt=False
            elif w=='wind':
                alt=verb or (b in OBJECTS|{'up','down','around','back'} and (not left or a in SUBJECT or a=='and'))
            elif w=='close':
                alt=(verb or (b in OBJECTS and a not in {'how','quite','very','too','so','as','is','was'})) and b not in {'to','by','friends','friend','enough','together','behind','attention'}
            elif w=='object':alt=verb or (b=='to' and a in SUBJECT)
            else:
                alt=verb or ((b in OBJECTS or b=='me') and (not left or a in SUBJECT or a=='and'))
                if w=='use' and a in {'of','in','for','good','no','the','any','make'}:alt=False
                if w=='present' and b in {'time','moment','day'}:alt=False
            if alt:phones=ALT[w].split()
        yield w,phones,t
        left=left+[w] if t==2 else []
def encode7(text,lex,symbols):
    ids=[1];tags=[1]
    for w,phones,t in select(text,lex):
        ids.extend(symbols[p] for p in phones)
        tags.extend([7]+[0]*(len(phones)-1))
        ids.append(1);tags.append(t)
    if len(ids)<3:raise ValueError('Enter words in English.')
    return ids,tags

def linked(text,syms,ids,tags):
    # Change the input only where the next word makes adjacent sounds ambiguous.
    seq=word_tags(text)
    starts=[i for i,t in enumerate(tags) if t==7]
    vowels={ix for p,ix in syms.items() if p[-1].isdigit()}
    assert len(starts)==len(seq)
    for j in range(len(seq)-2,-1,-1):
        w,t=seq[j]
        if t!=2:continue
        nxt=starts[j+1]
        if w=='the' and ids[nxt] in vowels:ids[starts[j]+1]=syms['IY0']
        if w in {"didn't","couldn't"} and (ids[nxt] in vowels or ids[nxt]==syms['Y']) and ids[nxt-2]==syms['N']:
            ids.insert(nxt-1,syms['T']);tags.insert(nxt-1,0)
    return ids,tags

STRONG={'was':'W AA1 Z','were':'W ER1','can':'K AE1 N','to':'T UW1','for':'F AO1 R'}
SPECIAL={'readpast':'R EH1 D','readnow':'R IY1 D','metal':'L EH1 D','leadverb':'L IY1 D',
         'tearwater':'T IH1 R','windturn':'W AY1 N D','nouncan':'K AE1 N'}
LEX={('willowvariant'+k):v.split() for k,v in {**STRONG,**SPECIAL}.items()}
pattern=re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)*")
def route11(txt):
    matches=list(pattern.finditer(txt))
    seq=word_tags(txt)
    assert len(matches)==len(seq)
    words=[w for w,t in seq]
    edits=[]
    start=0
    for i,(word,tag) in enumerate(seq):
        end=i
        while end+1<len(seq) and seq[end][1]==2 and end-i<10:end+=1
        left=words[start:i]
        right=words[i+1:end+1]
        a=left[-1] if left else ''
        b=right[0] if right else ''
        nextword=words[i+1] if i+1<len(seq) else ''
        key=None
        if word in STRONG:
            final=tag>=4
            contrast=tag==3 and (nextword in {'but','and','or','though','when','before'} or a in {'i','you','she','he','they','we','it','there','that'})
            emphasis=(matches[i].group()==word.upper() and not txt.isupper())
            if final or contrast or emphasis:key=word
            if word=='can' and a in ('a','the','this','that','empty','tin','my','your','each','one'):key='nouncan'
        if word=='read':
            # Inherit the existing tense rules except where explicit nearby cues resolve ambiguity.
            before=' '+' '.join(left[-6:])+' '
            after=' '+' '.join(right[:7])+' '
            if left[-2:] in [['have','you'],['has','she'],['has','he'],['had','you']]:key='readpast'
            if a in {'i','we','they','you'} and not key:
                prior=words[max(0,start-4):start] if start and seq[start-1][1]==3 and len(left)==1 else []
                around=' '+' '.join(prior)+' '+before+after
                if any(c in around for c in [' yesterday ',' last summer ',' last month ',' last weekend ',' last week ',' last year ',' last winter ',' last spring ',' last friday ',' last monday ',' last night ',' ago ']):key='readpast'
                elif any(c in around for c in [' every ',' each morning ',' each night ',' usually ',' often ',' always ',' regularly ',' on sundays ',' these days ']):key='readnow'
                if left[:-1] and left[-2] in ('did','can','will','could','to','should','would'):key='readnow'
        if word=='lead':
            if left[-2:] in (['made','of'],['full','of']) or b in ('pipes','paint','dust','poisoning','pipe','bullet','weight','weights','ore'):key='metal'
            if b in ('me','us','him','her','them','you') or right[:2]==['the','way']:key='leadverb'
        if word=='tear' and (b in ('fell','rolled','ran','slid','drop') or ('eye' in right and a in ('a','one','another'))):key='tearwater'
        if word=='wind' and b in ('the','my','your','this','that') and (not left or a in ('i','please','we','you','to','and')):key='windturn'
        if key:
            loc=matches[i]
            edits.append((loc.start(),loc.end(),'willowvariant'+key))
        if tag!=2:start=i+1
    for i,j,value in reversed(edits):txt=txt[:i]+value+txt[j:]
    return txt

def coordinated(text):
    # Recover the past in 'She sat down and read' where an isolated 'read' was taken as an imperative.
    pat=r"(?i)\b(?:sat|took|went|came|opened|picked|stopped|stood|lay|found|smiled|looked|pulled|turned)\b(?:\s+(?!(?:and|or|but|to|can|will|would|must|should|could|might|may|let|please)\b)[a-z']+){0,7}\s+and\s+(?:then\s+)?(read)\b"
    for match in reversed(list(re.finditer(pat,text))):
        a,b=match.span(1)
        text=text[:a]+'willowvariantreadpast'+text[b:]
    return text


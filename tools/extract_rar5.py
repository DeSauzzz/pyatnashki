"""Минимальный распаковщик RAR5 (store + алгоритм v5.0 без фильтров) для извлечения тестов."""
import sys, os, zlib

def vint(b, p):
    r = 0; s = 0
    while True:
        x = b[p]; p += 1
        r |= (x & 0x7f) << s; s += 7
        if not x & 0x80: return r, p

class Bits:
    def __init__(self, data): self.d = data; self.pos = 0  # позиция в битах
    def get(self, n):
        v = 0
        for _ in range(n):
            byte = self.d[self.pos >> 3] if (self.pos >> 3) < len(self.d) else 0
            v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v
    def align(self): self.pos = (self.pos + 7) & ~7

class Huff:
    def __init__(self, lengths):
        self.map = {}
        code = 0
        order = sorted((l, i) for i, l in enumerate(lengths) if l)
        prev = 0
        for l, i in order:
            code <<= (l - prev); prev = l
            self.map[(l, code)] = i
            code += 1
    def decode(self, br):
        code = 0
        for l in range(1, 16):
            code = (code << 1) | br.get(1)
            if (l, code) in self.map: return self.map[(l, code)]
        raise ValueError("bad huffman code")

NC, DC, LDC, RC = 306, 64, 16, 44

def read_tables(br):
    bl = []
    while len(bl) < 20:
        l = br.get(4)
        if l == 15:
            z = br.get(4)
            if z == 0: bl.append(15)
            else: bl.extend([0] * (z + 2))
        else: bl.append(l)
    bc = Huff(bl[:20])
    t = []
    total = NC + DC + LDC + RC
    while len(t) < total:
        n = bc.decode(br)
        if n < 16: t.append(n)
        elif n < 18:
            cnt = br.get(3) + 3 if n == 16 else br.get(7) + 11
            t.extend([t[-1]] * cnt)
        else:
            cnt = br.get(3) + 3 if n == 18 else br.get(7) + 11
            t.extend([0] * cnt)
    t = t[:total]
    return (Huff(t[:NC]), Huff(t[NC:NC + DC]), Huff(t[NC + DC:NC + DC + LDC]), Huff(t[NC + DC + LDC:]))

def slot_to_len(br, slot):
    if slot < 8: lb, ln = 0, 2 + slot
    else:
        lb = slot // 4 - 1
        ln = 2 + ((4 | (slot & 3)) << lb)
    if lb: ln += br.get(lb)
    return ln

def unpack5(data, usize):
    br = Bits(data); out = bytearray()
    olddist = [0, 0, 0, 0]; lastlen = 0; tables = None
    block_end = 0; last_block = False
    def read_block_header():
        nonlocal block_end, last_block, tables
        br.align()
        flags = br.get(8); chk = br.get(8)
        nb = ((flags >> 3) & 3) + 1
        size = 0
        for i in range(nb): size |= br.get(8) << (8 * i)
        c = 0x5a ^ flags ^ (size & 0xff) ^ ((size >> 8) & 0xff) ^ ((size >> 16) & 0xff)
        if (c & 0xff) != chk: raise ValueError("bad block checksum")
        start = br.pos
        block_end = start + (size - 1) * 8 + (flags & 7) + 1
        last_block = bool(flags & 0x40)
        if flags & 0x80: tables = read_tables(br)
    read_block_header()
    while len(out) < usize:
        if br.pos >= block_end:
            if last_block: break
            read_block_header()
        LD, DD, LDD, RD = tables
        s = LD.decode(br)
        if s < 256: out.append(s); continue
        if s >= 262:
            ln = slot_to_len(br, s - 262)
            ds = DD.decode(br)
            if ds < 4: db, dist = 0, 1 + ds
            else:
                db = ds // 2 - 1
                dist = 1 + ((2 | (ds & 1)) << db)
            if db:
                if db >= 4:
                    if db > 4: dist += br.get(db - 4) << 4
                    dist += LDD.decode(br)
                else: dist += br.get(db)
            if dist > 0x100:
                ln += 1
                if dist > 0x2000:
                    ln += 1
                    if dist > 0x40000: ln += 1
            olddist = [dist] + olddist[:3]
        elif s == 256: raise ValueError("filters not supported")
        elif s == 257:
            if not lastlen: continue
            ln, dist = lastlen, olddist[0]
        else:
            k = s - 258; dist = olddist[k]
            olddist = [dist] + olddist[:k] + olddist[k + 1:]
            ln = slot_to_len(br, RD.decode(br))
        lastlen = ln
        for _ in range(ln): out.append(out[-dist])
    return bytes(out[:usize])

def extract(path, dest):
    data = open(path, 'rb').read()
    assert data[:8] == b'Rar!\x1a\x07\x01\x00', "не RAR5"
    p = 8
    while p < len(data):
        p += 4
        hsize, q = vint(data, p); hstart = q
        htype, q = vint(data, q); hflags, q = vint(data, q)
        dsize = 0
        if hflags & 1: _, q = vint(data, q)
        if hflags & 2: dsize, q = vint(data, q)
        end = hstart + hsize
        if htype == 2:
            ff, q = vint(data, q); usize, q = vint(data, q); _, q = vint(data, q)
            if ff & 2: q += 4
            dcrc = None
            if ff & 4: dcrc = int.from_bytes(data[q:q + 4], 'little'); q += 4
            comp, q = vint(data, q); _, q = vint(data, q); nl, q = vint(data, q)
            name = data[q:q + nl].decode()
            payload = data[end:end + dsize]
            target = os.path.join(dest, name)
            if ff & 1:
                os.makedirs(target, exist_ok=True)
            else:
                method = (comp >> 7) & 7
                content = payload if method == 0 else unpack5(payload, usize)
                ok = dcrc is None or zlib.crc32(content) == dcrc
                os.makedirs(os.path.dirname(target), exist_ok=True)
                open(target, 'wb').write(content)
                print(f"{name}: метод {method}, CRC {'OK' if ok else 'ОШИБКА'}")
        elif htype == 5: break
        p = end + dsize

if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2])

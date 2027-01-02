def events(ids):
    """Last token per line of first user state, in the two pinned tokenizers."""
    end = ids.index(248046)
    pos = [i-1 for i in range(4,end) if ids[i]==198 and ids[i-1]!=198]
    if end>3 and ids[end-1]!=198:
        pos.append(end-1)
    return (pos or [max(0,end-1)])[-7:]

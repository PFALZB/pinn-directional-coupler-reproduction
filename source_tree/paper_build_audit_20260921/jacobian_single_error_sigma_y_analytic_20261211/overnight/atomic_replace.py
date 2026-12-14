"""Handle transient Windows sharing violations when publishing run files."""
import os
import time

replace_once = os.replace


def replace(src, dst, *args, **kwargs):
    for attempt in range(24):
        try:
            return replace_once(src,dst,*args,**kwargs)
        except PermissionError as error:
            if getattr(error,"winerror",None) not in (5,32,33) or attempt==23:
                raise
            time.sleep(min(.5,.025*2**attempt))


def install():
    os.replace = replace

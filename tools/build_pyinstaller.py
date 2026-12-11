import os, shutil, sys, traceback

_orig = shutil.copyfile

def _patched(src, dst, **kw):
    try:
        return _orig(src, dst, **kw)
    except Exception as e:
        try:
            print("COPYFAIL src=%r dst=%r" % (src, dst), flush=True)
            print("  src_exists=%s dst_exists=%s" % (os.path.exists(src), os.path.exists(dst)), flush=True)
            if os.path.exists(src):
                st = os.stat(src)
                print("  src_size=%s src_mode=%o" % (st.st_size, st.st_mode), flush=True)
            if os.path.exists(dst):
                st2 = os.stat(dst)
                print("  dst_size=%s dst_mode=%o" % (st2.st_size, st2.st_mode), flush=True)
            print("  err=%r" % (e,), flush=True)
        except Exception:
            traceback.print_exc()
        raise

shutil.copyfile = _patched

from PyInstaller.__main__ import run
sys.argv = ["pyinstaller"] + sys.argv[1:]
run()

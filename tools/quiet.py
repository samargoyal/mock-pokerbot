'''Import this first: programs started from here never open a window.'''
import subprocess
_P = subprocess.Popen
class Popen(_P):
    def __init__(self, *a, **k):
        k['creationflags'] = k.get('creationflags', 0) | 0x08000000 | 0x4000      # CREATE_NO_WINDOW, below normal priority
        super().__init__(*a, **k)
subprocess.Popen = Popen

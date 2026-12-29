import os
import tempfile

os.environ["SCAN_MOIRE_REMOVAL_DATA"] = tempfile.mkdtemp()      # logs of the tests stay out of the real folder

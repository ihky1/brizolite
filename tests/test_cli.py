import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from brizolite.cli import ask, fetch


class CLITest(unittest.TestCase):
    def test_questions(self):
        model = Mock()
        model.predict.return_value = {"q":{"Yes":.8,"No":.2}}
        self.assertEqual(ask(model,"text","question",[])["answer"],"Yes")
        self.assertEqual(model.predict.call_args.args[1]["q"]["type"],"noul")
        ask(model,"text","question",["A","B"])
        self.assertEqual(model.predict.call_args.args[1]["q"]["type"],"choice")
        for options in (["A"],["A"," A "],["A",""],list("abcdefghi")):
            with self.assertRaises(ValueError):
                ask(model,"text","question",options)

    @patch("brizolite.cli.urlopen")
    def test_cache(self,download):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"model"
            digest = hashlib.sha256(b"valid").hexdigest()
            with self.assertRaises(ValueError):
                fetch("url",path,digest,True)
            download.assert_not_called()
            download.return_value = BytesIO(b"bad")
            with self.assertRaises(ValueError):
                fetch("url",path,digest,False)
            self.assertFalse(path.exists())
            download.return_value = BytesIO(b"valid")
            fetch("url",path,digest,False)
            fetch("url",path,digest,True)
            self.assertEqual(download.call_count,2)

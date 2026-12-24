import importlib
import unittest

MODULES = [
    "uzbek_corpus",
    "uzbek_corpus.config",
    "uzbek_corpus.db",
    "uzbek_corpus.storage",
    "uzbek_corpus.qwen_client",
    "uzbek_corpus.validators.layout_analyzer",
    "uzbek_corpus.validators.layout_preprocessor",
    "uzbek_corpus.validators.table_validator",
    "uzbek_corpus.validators.text_normalizer",
    "uzbek_corpus.validators.content_classifier",
    "uzbek_corpus.validators.recovery_router",
    "uzbek_corpus.validators.quality_gate",
    "uzbek_corpus.pipeline.ocr_recovery",
    "uzbek_corpus.pipeline.manifest",
    "uzbek_corpus.pipeline.init_checkpoint",
    "uzbek_corpus.pipeline.job_builder",
    "uzbek_corpus.pipeline.correction_worker",
    "uzbek_corpus.pipeline.quality_processor",
    "uzbek_corpus.pipeline.recovery_sync",
    "uzbek_corpus.pipeline.text_recovery",
    "uzbek_corpus.pipeline.source_evidence",
    "uzbek_corpus.pipeline.source_recovery",
    "uzbek_corpus.pipeline.vision_recovery",
    "uzbek_corpus.pipeline.column_recovery",
    "uzbek_corpus.pipeline.candidate_selector",
    "uzbek_corpus.pipeline.retry_scheduler",
    "uzbek_corpus.pipeline.orchestrator",
    "uzbek_corpus.pipeline.monitor",
    "uzbek_corpus.pipeline.dataset_builder",
]


class TestPackageImports(unittest.TestCase):
    def test_all_modules_import_cleanly(self):
        for mod_name in MODULES:
            with self.subTest(module=mod_name):
                mod = importlib.import_module(mod_name)
                self.assertIsNotNone(mod)


if __name__ == "__main__":
    unittest.main()

"""Headless runtime and CLI behavior using real domain components."""

from tests.test_graph_initialization import FreshPythonTestCase
from tests.test_memory_runtime import NO_AI_IMPORTS


class TestHeadlessRuntime(FreshPythonTestCase):
    def test_shareable_configuration_round_trip_is_detached_and_preserves_world(self):
        self.run_python(NO_AI_IMPORTS + '''
import json
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
graph = GraphManager()
controller = GameplayController(graph, {'headless':True, 'memory':{'mode':'basic'},
    'characters':{'count':1,'use_llm':False}, 'checkpoint':{'auto_enabled':False},
    'render':{'vsync':False}, 'private_path':'/private/not-shareable'})
try:
    actor = next(iter(controller.characters.values()))
    render_config = controller.config['render']
    exported = controller.export_configuration()
    assert exported == {'version':1, 'config':{'target_fps':60,
        'render':{'background_color':[20, 50, 80]}}}
    assert 'private' not in json.dumps(exported)
    assert 'vsync' not in json.dumps(exported)
    exported['config']['render']['background_color'][0] = 9
    assert 'background_color' not in controller.config['render']

    document = json.loads(json.dumps({'version':1, 'config':{'target_fps':37,
        'render':{'background_color':[12, 34, 56]}}}))
    assert controller.import_configuration(document) is True
    document['config']['render']['background_color'][0] = 200
    assert controller.export_configuration() == {'version':1, 'config':{
        'target_fps':37, 'render':{'background_color':[12, 34, 56]}}}
    assert controller.config['render'] is render_config
    assert render_config['vsync'] is False
    assert controller.config['private_path'] == '/private/not-shareable'
    assert controller.headless and controller.graph_manager is graph
    assert next(iter(controller.characters.values())) is actor
finally:
    controller.close()
''')

    def test_legacy_configuration_migrates_only_supported_present_fields(self):
        self.run_python(NO_AI_IMPORTS + '''
import json
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
graph = GraphManager()
controller = GameplayController(graph, {'headless':True, 'target_fps':29,
    'memory':{'mode':'basic'}, 'characters':{'count':1,'use_llm':False},
    'checkpoint':{'auto_enabled':False},
    'render':{'background_color':[1, 2, 3], 'vsync':False}})
try:
    actor = next(iter(controller.characters.values()))
    render_config = controller.config['render']
    archived = json.loads(json.dumps({'version':'1.0', 'timestamp':17,
        'system_health':{'raw':'ignored'}, 'config':{'target_fps':42,
        'headless':False, 'checkpoint':{'directory':'/not-imported'},
        'render':{'background_color':[90, 80, 70], 'vsync':True}}}))
    assert controller.import_configuration(archived) is True
    assert controller.config['target_fps'] == 42
    assert controller.config['render'] == {'background_color':[90, 80, 70], 'vsync':False}
    assert controller.config['render'] is render_config
    assert controller.headless and controller.graph_manager is graph
    assert next(iter(controller.characters.values())) is actor
    assert controller.import_configuration({'version':'1.0', 'config':{'target_fps':23}}) is True
    assert controller.config['render']['background_color'] == [90, 80, 70]
    assert controller.import_configuration({'version':'1.0', 'config':{'target_fps':2**31}}) is True
    assert controller.config['target_fps'] == 2**31
    assert controller.import_configuration({'version':'1.0', 'config':{'target_fps':23}}) is True
    assert controller.import_configuration({'version':'1.0', 'config':{
        'render':{'background_color':[4, 5, 6]}}}) is True
    assert controller.config['target_fps'] == 23
    assert controller.import_configuration({'version':'1.0', 'config':{
        'headless':False, 'render':{'vsync':True}}}) is False
    assert controller.config['target_fps'] == 23
    assert controller.config['render']['background_color'] == [4, 5, 6]
finally:
    controller.close()
''')

    def test_configuration_rejects_invalid_documents_atomically_and_sanitizes_logs(self):
        self.run_python(NO_AI_IMPORTS + '''
import copy, io, logging
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
controller = GameplayController(GraphManager(), {'headless':True, 'target_fps':31,
    'memory':{'mode':'basic'}, 'characters':{'count':1,'use_llm':False},
    'checkpoint':{'auto_enabled':False},
    'render':{'background_color':[1, 2, 3], 'vsync':False}})
logger = logging.getLogger('tiny_gameplay_controller')
stream = io.StringIO()
handler = logging.StreamHandler(stream)
logger.setLevel(logging.WARNING)
logger.addHandler(handler)
try:
    baseline = copy.deepcopy(controller.config)
    graph, actor = controller.graph_manager, next(iter(controller.characters.values()))
    render_config = controller.config['render']
    def v1(fps=35, color=None):
        return {'version':1, 'config':{'target_fps':fps,
            'render':{'background_color':[10, 20, 30] if color is None else color}}}
    invalid = [None, 'raw-secret-XYZ', {}, {'version':2, 'config':{}},
        {'version':1.0, 'config':{}}, {'version':'1', 'config':{}},
        {'version':True, 'config':{}}, {'version':1, 'config':{}},
        {'version':1, 'config':v1()['config'], 'private-secret-XYZ':'value'},
        {'version':1, 'config':{**v1()['config'], 'private-secret-XYZ':'value'}},
        {'version':1, 'config':{'target_fps':35, 'render':{
            'background_color':[10,20,30], 'private-secret-XYZ':'value'}}},
        v1(fps=0), v1(fps=-1), v1(fps=True), v1(fps=2.0), v1(fps='35'), v1(fps=10**1000),
        v1(color=[10,20]), v1(color=[10,20,256]), v1(color=[10,-1,20]),
        v1(color=[10,False,20]), v1(color=[10,2.0,20]), v1(color='raw-secret-XYZ'),
        {'version':'1.0', 'config':{'target_fps':35,
            'render':{'background_color':[1, 2, 'raw-secret-XYZ']}}},
        {'version':'1.0', 'config':{'target_fps':35, 'render':'raw-secret-XYZ'}},
        {'version':'1.0', 'config':{'not-supported':'raw-secret-XYZ'}}]
    for document in invalid:
        stream.seek(0); stream.truncate(0)
        assert controller.import_configuration(document) is False, document
        assert controller.config == baseline, document
        assert controller.config['render'] is render_config
        assert controller.graph_manager is graph and next(iter(controller.characters.values())) is actor
        message = stream.getvalue()
        assert message and 'configuration' in message.lower(), message
        assert 'secret-XYZ' not in message and 'value' not in message, message

    controller.config['render'] = 'local-secret-XYZ'
    damaged = copy.deepcopy(controller.config)
    assert controller.import_configuration(v1()) is False
    assert controller.config == damaged
    try:
        controller.export_configuration()
    except ValueError as error:
        assert 'config.render' in str(error) and 'secret-XYZ' not in str(error)
    else:
        raise AssertionError('An invalid live render setting was exported')
finally:
    logger.removeHandler(handler)
    controller.close()
''')

    def test_system_health_report_is_headless_safe_detached_and_sanitized(self):
        self.run_python(NO_AI_IMPORTS + '''
import json
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
controller = GameplayController(GraphManager(), {'headless':True,
    'memory':{'mode':'basic'}, 'characters':{'count':1,'use_llm':False},
    'checkpoint':{'auto_enabled':False}})
try:
    controller.game_statistics.update(actions_executed=3, actions_failed=2, errors_recovered=1)
    controller.initialization_errors.append('raw initialization secret')
    report = controller.get_system_health_report()
    assert report['systems']['map_controller'] == 'disabled'
    assert report['systems']['graph_manager'] == 'healthy'
    assert report['systems']['gametime_manager'] == 'healthy'
    assert report['systems']['characters'] == 'healthy'
    assert report['overall_health'] == 'healthy'
    assert report['character_count'] == 1
    assert report['game_statistics']['actions_executed'] == 3
    assert report['game_statistics']['actions_failed'] == 2
    assert report['recovery']['state'] == 'trusted'
    assert report['initialization_error_count'] == 1
    assert 'raw initialization secret' not in json.dumps(report)
    report['systems']['graph_manager'] = 'failed'
    report['game_statistics']['actions_executed'] = 999
    report['recovery']['safe_actions'].append('tampered')
    assert controller.get_system_health_report()['systems']['graph_manager'] == 'healthy'
    assert controller.game_statistics['actions_executed'] == 3
    assert controller.get_recovery_status()['safe_actions'] == ()

    controller._record_runtime_fault('action', 'actor', 'isolated incident',
        cause=RuntimeError('raw exception secret'), actor_id='actor secret')
    isolated = controller.get_system_health_report()
    assert isolated['overall_health'] == 'degraded'
    assert isolated['recovery']['actor_incident'] is True
    assert isolated['recovery']['state'] == 'trusted'
    assert 'secret' not in json.dumps(isolated)
    controller._record_runtime_fault('planning', 'actor', 'verified recovery',
        incident_id=controller._recovery.actor_incident['incident_id'], disposition='recovered')
    recovered = controller.get_system_health_report()
    assert recovered['overall_health'] == 'healthy'
    assert recovered['recovery']['actor_incident'] is True
    controller.characters = None
    controller.update_game_state(1.0)
    halted = controller.get_system_health_report()
    assert halted['overall_health'] == 'critical'
    assert halted['systems']['characters'] == 'failed'
    assert halted['character_count'] is None
    assert halted['recovery']['state'] == 'halted'
    assert halted['recovery']['safe_actions'] == ['export_diagnostics', 'quit']
    assert 'secret' not in json.dumps(halted)
finally:
    controller.close()
''')

    def test_configured_ai_load_failure_is_recorded_and_not_retried_per_turn(self):
        self.run_python('''
from unittest.mock import patch
from tiny_brain_io import TinyBrainIO
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
controller = GameplayController(GraphManager(), {'headless':True,
    'memory':{'mode':'basic'}, 'characters':{'count':1,'use_llm':True},
    'checkpoint':{'auto_enabled':False}})
try:
    strategy = controller.strategy_manager
    strategy.model_name = 'configured-model'
    character = next(iter(controller.characters.values()))
    cause = OSError('Controlled missing model assets')
    with patch.object(TinyBrainIO, 'load_model', side_effect=cause) as loader:
        controller.update_game_state(1.0)
        controller.update_game_state(1.0)
    assert loader.call_count == 1, loader.call_count
    assert strategy.use_llm
    assert strategy.llm_status == 'unavailable'
    assert strategy.llm_load_error is cause
    assert loader.call_args.args == ('configured-model',)
finally:
    controller.close()
''')

    def test_configured_ai_reuses_ready_real_provider(self):
        self.run_python('''
from unittest.mock import patch
from tiny_brain_io import TinyBrainIO
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
controller = GameplayController(GraphManager(), {'headless':True,
    'memory':{'mode':'basic'}, 'characters':{'count':1,'use_llm':True},
    'checkpoint':{'auto_enabled':False}})
def loaded(provider, model_name):
    provider.model = object()  # External model load boundary only; no inference claimed.
try:
    strategy = controller.strategy_manager
    character = next(iter(controller.characters.values()))
    with patch.object(TinyBrainIO, 'load_model', autospec=True, side_effect=loaded) as loader, (
        patch.object(TinyBrainIO, 'input_to_model', return_value='1')
    ):
        controller.update_game_state(1.0)
        provider = strategy.brain_io
        controller.update_game_state(1.0)
    assert loader.call_count == 1, loader.call_count
    assert isinstance(provider, TinyBrainIO)
    assert strategy.brain_io is provider
    assert strategy.llm_status == 'ready'
finally:
    controller.close()
''')

    def test_invalid_character_input_raises_instead_of_exiting_process(self):
        self.run_python(NO_AI_IMPORTS + '''
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
try:
    GameplayController(GraphManager(), {'headless':True, 'memory':{'mode':'basic'},
        'characters':{'count':1, 'use_llm':False, 'use_custom':True,
            'character_data':[{'name':'Invalid job', 'job':'No such job 654'}]},
        'checkpoint':{'auto_enabled':False}})
except RuntimeError as error:
    assert 'character' in str(error).lower()
else:
    raise AssertionError('Invalid required Character input was accepted')
''')

    def test_controller_creates_real_characters_without_rendering(self):
        self.run_python(NO_AI_IMPORTS + '''
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
from tiny_characters import Character
graph = GraphManager()
controller = GameplayController(graph, {'headless': True,
    'memory': {'mode':'basic'}, 'characters': {'count':2, 'use_llm':False},
    'checkpoint': {'auto_enabled':False}})
try:
    assert len(controller.characters) == 2
    assert all(isinstance(c, Character) and c._initialized for c in controller.characters.values())
    assert all(c.graph_manager is graph for c in controller.characters.values())
    assert controller.screen is None and controller.clock is None
    assert controller.map_controller is None
    assert not controller.ui_fonts and not controller.ui_panels
    assert not controller.initialization_errors, controller.initialization_errors
    assert controller.recovery_manager.get_system_status()['map_controller'] == 'disabled'
    assert not controller.recovery_manager.attempt_recovery('map_controller')
    controller.add_event_notification('Real console feedback')
    controller.render()
    controller.handle_events()
    assert not (blocked & sys.modules.keys())
finally:
    controller.close()
    controller.close()
''')

    def test_required_character_failure_is_not_replaced_by_a_fake(self):
        self.run_python(NO_AI_IMPORTS + '''
from unittest.mock import patch
from tiny_gameplay_controller import GameplayController
from tiny_characters import Character
from tiny_graph_manager import GraphManager
with patch.object(Character, '__init__', side_effect=RuntimeError('Controlled real constructor failure')):
    try:
        GameplayController(GraphManager(), {'headless':True, 'memory':{'mode':'basic'},
            'characters':{'count':1,'use_llm':False}, 'checkpoint':{'auto_enabled':False}})
    except RuntimeError as error:
        assert 'character' in str(error).lower()
    else:
        raise AssertionError('Failed required Character replaced or ignored')
assert not (blocked & sys.modules.keys())
''')

    def test_headless_checkpoint_clock_does_not_start_already_due(self):
        self.run_python(NO_AI_IMPORTS + '''
from tiny_gameplay_controller import GameplayController, _ticks_ms
from tiny_graph_manager import GraphManager
controller = GameplayController(GraphManager(), {'headless':True,
    'memory':{'mode':'basic'}, 'characters':{'count':0,'use_llm':False}})
try:
    assert not controller.checkpoint_manager.should_checkpoint(_ticks_ms())
finally:
    controller.close()
assert not (blocked & sys.modules.keys())
''')


class TestMinimalRunner(FreshPythonTestCase):
    def test_demo_returns_real_registered_state_and_memories(self):
        self.run_python(NO_AI_IMPORTS + '''
from demo_minimal_integration import demonstrate_minimal_integration
from tiny_characters import Character
controller = demonstrate_minimal_integration({'characters':{'count':7,'use_llm':True}})
try:
    assert len(controller.characters) == 7
    assert all(isinstance(c, Character) for c in controller.characters.values())
    assert controller.headless and not controller.strategy_manager.use_llm
    event = controller.event_handler.get_event('Minimal Startup Check')
    assert event is not None
    assert controller.graph_manager.G.has_node(event)
    for char in controller.characters.values():
        recent = char.recall_recent_memories()
        assert len(recent) == 1
        assert recent[0].description == f'{char.name} observed Minimal Startup Check'
        assert recent[0].importance_score == 1
        assert char.memory_manager.mode == 'basic'
    assert controller.game_statistics['actions_executed'] == 0
    assert not controller.checkpoint_manager.auto_checkpoint_enabled
    assert controller._temporary_checkpoint_directory is None
    assert not (blocked & sys.modules.keys())
finally:
    controller.close()
''')

    def test_invalid_visual_headless_and_empty_minimal_fail_before_imports(self):
        self.run_python(NO_AI_IMPORTS + '''
import main
from unittest.mock import patch
for args in (['--headless'], ['--mode','visual','--headless'],
             ['--mode','minimal','--characters','0'],
             ['--mode','minimal','--characters','-1']):
    with patch('sys.argv',['main.py', *args]), patch.object(main,'check_dependencies',
            side_effect=AssertionError('Dependency check happened before CLI validation')):
        try:
            main.main()
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError('Invalid CLI arguments accepted')
assert not (blocked & sys.modules.keys())
''')

    def test_required_demo_failure_produces_nonzero_cli_result(self):
        self.run_python(NO_AI_IMPORTS + '''
from unittest.mock import patch
import main
with patch('sys.argv',['main.py','--mode','minimal','--headless']), \
        patch('demo_minimal_integration.demonstrate_minimal_integration',
              side_effect=RuntimeError('Controlled required demo failure')):
    assert main.main() == 1
''')


class TestVisualLifecycle(FreshPythonTestCase):
    def test_imported_presentation_settings_and_degraded_health(self):
        self.run_python(NO_AI_IMPORTS.replace("'pygame', ", '') + '''
import json, os, tempfile
from pathlib import Path
from unittest.mock import patch
import pygame
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
root = Path.cwd()
sys.path.insert(0, str(root))
config = {'memory':{'mode':'basic'}, 'characters':{'count':0,'use_llm':False},
    'checkpoint':{'auto_enabled':False},
    'map':{'image_path':str(root/'assets/default_map.png')}}
with tempfile.TemporaryDirectory() as directory:
    os.chdir(directory)
    pygame.quit()
    controller = GameplayController(GraphManager(), config)
    try:
        clock, surface, map_controller = controller.clock, controller.screen, controller.map_controller
        document = {'version':1, 'config':{'target_fps':37,
            'render':{'background_color':[12, 34, 56]}}}
        assert controller.import_configuration(document) is True
        assert controller.clock is clock and controller.screen is surface
        assert controller.map_controller is map_controller
        assert controller.get_system_health_report()['systems']['map_controller'] == 'healthy'
        with patch.object(map_controller, 'render'), patch.object(controller, '_render_ui_panels'):
            controller.render()
            assert controller.screen.get_at((5, 5))[:3] == (12, 34, 56)

        with patch.object(map_controller, 'render', side_effect=RuntimeError('render-secret-XYZ')):
            controller.render()
        report = controller.get_system_health_report()
        assert report['systems']['map_controller'] == 'degraded'
        assert report['overall_health'] == 'degraded'
        assert report['recovery']['state'] == 'degraded'
        assert report['recovery']['presentation_incident'] is True
        assert report['recovery']['safe_actions'] == ['retry_draw']
        assert 'render-secret-XYZ' not in json.dumps(report)

        class ObservedClock:
            def __init__(self, real_clock):
                self.real_clock, self.calls = real_clock, []
            def tick(self, fps):
                self.calls.append(fps)
                return self.real_clock.tick(fps)
        observed = ObservedClock(clock)
        controller.clock = observed
        controller.paused = True
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        controller.game_loop()
        assert observed.calls == [37], observed.calls
    finally:
        controller.close()
        pygame.quit()
''')

    def test_created_surface_on_borrowed_display_is_released(self):
        self.run_python(NO_AI_IMPORTS.replace("'pygame', ", '') + '''
import os, tempfile
from pathlib import Path
from unittest.mock import patch
import pygame
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
root = Path.cwd()
sys.path.insert(0, str(root))
config = {'memory':{'mode':'basic'}, 'characters':{'count':0,'use_llm':False},
    'checkpoint':{'auto_enabled':False},
    'map':{'image_path':str(root/'assets/default_map.png')}}
with tempfile.TemporaryDirectory() as directory:
    os.chdir(directory)
    pygame.quit()
    pygame.display.init()
    assert pygame.display.get_surface() is None
    controller = GameplayController(GraphManager(), config)
    assert controller.screen is pygame.display.get_surface()
    assert controller.screen is not None
    controller.close()
    controller.close()
    assert pygame.display.get_init(), 'Borrowed subsystem was shut down'
    assert pygame.display.get_surface() is None, 'Controller window leaked'
    assert not pygame.font.get_init()

    # A failed renderer startup must restore the same borrowed state.
    with patch('tiny_map_controller.MapController', side_effect=RuntimeError('Controlled renderer failure')):
        try:
            GameplayController(GraphManager(), config)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Required renderer failure was hidden')
    assert pygame.display.get_init()
    assert pygame.display.get_surface() is None
    assert not pygame.font.get_init()
    pygame.quit()
assert not (blocked & sys.modules.keys())
''')

    def test_host_replacement_surface_survives_controller_cleanup(self):
        self.run_python(NO_AI_IMPORTS.replace("'pygame', ", '') + '''
import os, tempfile
from pathlib import Path
import pygame
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
root = Path.cwd()
sys.path.insert(0, str(root))
config = {'memory':{'mode':'basic'}, 'characters':{'count':0,'use_llm':False},
    'checkpoint':{'auto_enabled':False},
    'map':{'image_path':str(root/'assets/default_map.png')}}
with tempfile.TemporaryDirectory() as directory:
    os.chdir(directory)
    pygame.quit()
    pygame.display.init()
    controller = GameplayController(GraphManager(), config)
    original = controller.screen
    pygame.display.quit()
    pygame.display.init()
    replacement = pygame.display.set_mode((100,100))
    assert replacement is not original
    controller.close()
    assert pygame.display.get_init()
    assert pygame.display.get_surface() is replacement
    pygame.quit()
assert not (blocked & sys.modules.keys())
''')

    def test_borrowed_independent_subsystems_survive_cleanup(self):
        self.run_python(NO_AI_IMPORTS.replace("'pygame', ", '') + '''
import os, tempfile
from pathlib import Path
import pygame
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
root = Path.cwd()
sys.path.insert(0, str(root))
config = {'memory':{'mode':'basic'}, 'characters':{'count':0,'use_llm':False},
    'checkpoint':{'auto_enabled':False},
    'map':{'image_path':str(root/'assets/default_map.png')}}
with tempfile.TemporaryDirectory() as directory:
    os.chdir(directory)
    pygame.quit()
    pygame.display.init()
    foreign_display = pygame.display.set_mode((100,100))
    borrower = GameplayController(GraphManager(), config)
    assert borrower.screen is foreign_display
    borrower.close()
    assert pygame.display.get_init()
    assert pygame.display.get_surface() is foreign_display
    assert not pygame.font.get_init()
    pygame.quit()
    pygame.font.init()
    font_borrower = GameplayController(GraphManager(), config)
    font_borrower.close()
    assert pygame.font.get_init()
    assert not pygame.display.get_init()
    pygame.quit()
assert not (blocked & sys.modules.keys())
''')

    def test_real_renderer_and_owned_cleanup(self):
        self.run_python(NO_AI_IMPORTS.replace("'pygame', ", '') + '''
import os, tempfile
from pathlib import Path
import pygame
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
root = Path.cwd()
sys.path.insert(0, str(root))
config = {'memory':{'mode':'basic'}, 'characters':{'count':0,'use_llm':False},
    'checkpoint':{'auto_enabled':False},
    'map':{'image_path':str(root/'assets/default_map.png')}}
with tempfile.TemporaryDirectory() as directory:
    os.chdir(directory)
    pygame.quit()
    controller = GameplayController(GraphManager(), config)
    assert pygame.display.get_init() and pygame.font.get_init()
    assert controller.screen is not None and controller.map_controller is not None
    assert controller.ui_fonts and controller.ui_panels
    controller.render()
    controller.close()
    controller.close()
    assert config["characters"]["count"] == 0
    assert not pygame.get_init()
    pygame.init()
    foreign_display = pygame.display.set_mode((100,100))
    borrower = GameplayController(GraphManager(), config)
    borrower.close()
    assert pygame.get_init()
    assert pygame.display.get_surface() is foreign_display
    pygame.quit()
assert not (blocked & sys.modules.keys())
''')


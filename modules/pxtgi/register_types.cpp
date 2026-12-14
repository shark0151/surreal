#include "register_types.h"

#include "nodes/physx_gi_effect.h"
#include "nodes/pxtgi_3d.h"
#include "nodes/pxtgi_emission_meter.h"

#include "core/object/class_db.h"

#ifdef TOOLS_ENABLED
#include "editor/editor_node.h"
#include "editor/plugins/editor_plugin.h"
#include "editor/pxtgi_emission_dialog.h"

class PXTGIEditorPlugin : public EditorPlugin {
	GDCLASS(PXTGIEditorPlugin, EditorPlugin);

public:
	virtual String get_plugin_name() const override { return "PXTGI"; }

	PXTGIEditorPlugin() {
		PXTGIEmissionDialog *emission_dialog = memnew(PXTGIEmissionDialog);
		EditorNode::get_singleton()->get_gui_base()->add_child(emission_dialog);
		Ref<EditorInspectorPluginPXTGI> inspector;
		inspector.instantiate();
		inspector->set_dialog(emission_dialog);
		add_inspector_plugin(inspector);
	}
};
#endif

void initialize_pxtgi_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SCENE) {
		GDREGISTER_CLASS(PXTGI3D);
		GDREGISTER_CLASS(PXTGIEmissionMeter);
		GDREGISTER_INTERNAL_CLASS(PhysXGIEffect);
	}
#ifdef TOOLS_ENABLED
	if (p_level == MODULE_INITIALIZATION_LEVEL_EDITOR) {
		GDREGISTER_INTERNAL_CLASS(PXTGIEmissionDialog);
		GDREGISTER_INTERNAL_CLASS(EditorInspectorPluginPXTGI);
		EditorPlugins::add_by_type<PXTGIEditorPlugin>();
	}
#endif
}

void uninitialize_pxtgi_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SCENE) {
		PhysXGIEffect::free_shared();
		PXTGI3D::free_shared();
	}
}

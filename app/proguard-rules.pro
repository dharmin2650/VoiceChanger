# Add project specific ProGuard rules here.
# ONNX Runtime ships its own consumer rules in the AAR; this keep rule is
# belt-and-braces so R8 never strips the JNI bridge classes.
-keep class ai.onnxruntime.** { *; }

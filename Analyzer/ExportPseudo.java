import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;

import ghidra.app.decompiler.DecompInterface;
import ghidra.program.model.block.BasicBlockModel;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionManager;
import ghidra.program.model.listing.Instruction;
import ghidra.util.task.ConsoleTaskMonitor;

public class ExportPseudo extends ghidra.app.script.GhidraScript {

    private static String sha256Hex(String s) {
        try {
            MessageDigest msg_digest = MessageDigest.getInstance("SHA-256");
            byte[] digest_bytes = msg_digest.digest(s.getBytes(StandardCharsets.UTF_8));
            StringBuilder str_builder = new StringBuilder();
            for (byte b : digest_bytes) str_builder.append(String.format("%02x", b));
            return str_builder.toString();
        } catch (Exception e) {
            return "";
        }
    }

    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        if (args == null || args.length < 1) {
            printerr("Ghidra Script: Missing output path argument");
            return;
        }
        String outPath = args[0];
        String library = (args.length > 1) ? args[1] : "unknown";

        DecompInterface iface = new DecompInterface();
        iface.openProgram(currentProgram);

        ConsoleTaskMonitor monitor = new ConsoleTaskMonitor();
        FunctionManager fm = currentProgram.getFunctionManager();

        BasicBlockModel bbModel = new BasicBlockModel(currentProgram, true);

        String programPath = currentProgram.getExecutablePath();
        String arch = currentProgram.getLanguageID().toString();
        int pointer_size_bits = currentProgram.getDefaultPointerSize() * 8;
        String compiler = currentProgram.getCompilerSpec().getCompilerSpecID().toString();

        JsonObject res = new JsonObject();

        for (Function f : fm.getFunctions(true)) {
            String code = "";
            try {
                var decRes = iface.decompileFunction(f, 60, monitor);
                if (decRes != null && decRes.getDecompiledFunction() != null) {
                    code = decRes.getDecompiledFunction().getC();
                }
            } catch (Exception e) {
                code = "";
                printerr("Ghidra Script: Decompiling step failed for " + f.getName() + ": " + e);
            }

            int bb_ctr = 0;
            try {
                var blocks = bbModel.getCodeBlocksContaining(f.getBody(), monitor);
                while (blocks.hasNext()) {
                    blocks.next();
                    bb_ctr++;
                }
            } catch (Exception e) {
                bb_ctr = -1;
            }

            String opcodeHash = "";
            try {
                List<String> opcodes = new ArrayList<>();
                Iterator<Instruction> it = currentProgram.getListing().getInstructions(f.getBody(), true);
                while (it.hasNext()) opcodes.add(it.next().getMnemonicString());
                opcodeHash = sha256Hex(String.join(" ", opcodes));
            } catch (Exception e) {
                opcodeHash = "";
            }

            long start_effective_addr = f.getEntryPoint().getOffset();
            long end_effective_addr = f.getBody().getMaxAddress().getOffset();

            JsonObject json = new JsonObject();
            json.addProperty("address", f.getEntryPoint().toString());
            json.addProperty("start_effective_addr", "0x" + Long.toHexString(start_effective_addr));
            json.addProperty("decompiled_code", code);
            json.addProperty("project", programPath);
            json.addProperty("bb_num", bb_ctr);
            json.addProperty("ptr_size_bits", pointer_size_bits);
            json.addProperty("library", library);
            json.addProperty("size", f.getBody().getNumAddresses());
            json.addProperty("end_effective_addr", "0x" + Long.toHexString(end_effective_addr));
            json.addProperty("name", f.getName());
            json.addProperty("hashopcodes", opcodeHash);
            json.addProperty("arch", arch);
            json.addProperty("compiler", compiler);

            res.add(f.getEntryPoint().toString(), json);
        }

        Gson gson = new GsonBuilder().setPrettyPrinting().create();
        try (FileWriter fw = new FileWriter(outPath)) {
            fw.write(gson.toJson(res));
        }

        println("Ghidra Script: Wrote " + res.size() + " functions to " + outPath);
    }
}

import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.HashSet;
import java.util.TreeSet;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.google.gson.JsonArray;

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

    private Set<Function> directTargets(Function caller, FunctionManager fm) throws Exception {
        Set<Function> targets = new HashSet<>();
        var instructions = currentProgram.getListing().getInstructions(caller.getBody(), true);
        while (instructions.hasNext()) {
            monitor.checkCancelled();
            Instruction instruction = instructions.next();
            var flow = instruction.getFlowType();
            if (!flow.isCall() || flow.isComputed()) continue;
            for (var address : instruction.getFlows()) {
                Function target = fm.getFunctionAt(address);
                if (target != null) targets.add(target);
            }
        }
        return targets;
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

        Set<String> requested = new HashSet<>();
        String entryName = null;
        boolean graphOnly = false;
        boolean includeDirectCalls = false;
        for (int i = 2; i < args.length; i++) {
            if ("--graph-only".equals(args[i])) {
                graphOnly = true;
            } else if ("--include-direct-calls".equals(args[i])) {
                includeDirectCalls = true;
            } else if (args[i].startsWith("--direct-calls-from=")) {
                entryName = args[i].substring("--direct-calls-from=".length());
            } else {
                requested.add(args[i]);
            }
        }

        if (graphOnly && includeDirectCalls) {
            throw new IllegalArgumentException("Choose either --graph-only or --include-direct-calls");
        }
        FunctionManager fm = currentProgram.getFunctionManager();
        Set<Function> targets = new HashSet<>();
        if (entryName != null) {
            Function entry = null;
            for (Function f : fm.getFunctions(true)) {
                if (!entryName.equals(f.getName())) continue;
                if (entry != null) throw new IllegalArgumentException("Ambiguous entry point: " + entryName);
                entry = f;
            }
            if (entry == null) throw new IllegalArgumentException("Entry point not found: " + entryName);
            targets = directTargets(entry, fm);
        }

        DecompInterface iface = new DecompInterface();
        if (!graphOnly) iface.openProgram(currentProgram);

        ConsoleTaskMonitor monitor = new ConsoleTaskMonitor();

        BasicBlockModel bbModel = new BasicBlockModel(currentProgram, true);

        String programPath = currentProgram.getExecutablePath();
        String arch = currentProgram.getLanguageID().toString();
        int pointer_size_bits = currentProgram.getDefaultPointerSize() * 8;
        String compiler = currentProgram.getCompilerSpec().getCompilerSpecID().toString();

        JsonObject res = new JsonObject();

        for (Function f : fm.getFunctions(true)) {
            if (entryName != null && !targets.contains(f)) continue;
            if (!requested.isEmpty() && !requested.contains(f.getName())) continue;
            String entryAddress = f.getEntryPoint().toString();
            JsonObject json = new JsonObject();
            json.addProperty("address", entryAddress);
            if (includeDirectCalls || graphOnly) {
                var addresses = new TreeSet<String>();
                for (Function target : directTargets(f, fm)) {
                    if (!target.isExternal()) addresses.add(target.getEntryPoint().toString());
                }
                JsonArray callees = new JsonArray();
                for (String address : addresses) callees.add(address);
                json.add("direct_callees", callees);
            }
            res.add(entryAddress, json);
            if (graphOnly) continue;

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

            Function destination = f.getThunkedFunction(true);
            if (destination != null && destination.isExternal()) {
                json.addProperty("imported_symbol", destination.getName());
            }

            JsonArray callSites = new JsonArray();
            for (var reference : currentProgram.getReferenceManager()
                    .getReferencesTo(f.getEntryPoint())) {
                if (!reference.getReferenceType().isCall()) continue;
                var address = reference.getFromAddress();
                Function caller = fm.getFunctionContaining(address);
                JsonObject site = new JsonObject();
                site.addProperty("address", address.toString());
                if (caller != null) {
                    site.addProperty("caller", caller.getName());
                    site.addProperty("caller_address", caller.getEntryPoint().toString());
                }
                callSites.add(site);
            }
            json.add("call_sites", callSites);

        }

        Gson gson = new GsonBuilder().setPrettyPrinting().create();
        try (FileWriter fw = new FileWriter(outPath)) {
            fw.write(gson.toJson(res));
        }

        println("Ghidra Script: Wrote " + res.size() + " functions to " + outPath);
    }
}
